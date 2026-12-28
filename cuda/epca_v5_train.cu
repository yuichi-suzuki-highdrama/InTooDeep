// nvcc -O3 -std=c++20 --expt-relaxed-constexpr epca_v5_train.cu -lcublas -lcusolver -o epca_v5_train
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#undef __grid_constant__
#define __grid_constant__
#endif
#include "epca_vmem_v5.cuh"
static_assert(sizeof(hy::vmem_format::VmemWeightsDisk) == 6568992);
#include <cublas_v2.h>
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>

namespace trainer {
using namespace std;
using namespace hy::vmem_format;
using Rec=VmemExtractOutRecord;
using Cap=VmemCapsuleDisk;
using Weights=VmemWeightsDisk;
constexpr int D=LatentDim,G=GlobalHeads,R=DflyAdapterRank,P=SummaryDim,C=CueDim;
using Vec=vector<float>;
void check(bool ok,string why){ if(!ok)throw runtime_error(why); }
struct Options {
    float rho=.0625f,gain=1.25f,sink=.25f,lr=.002f;
    int epochs=50;
};
struct File{
    VmemExtractFileHeader hdr;
    vector<Rec> rows;
};
File read_file(const string &path){
    File f;
    ifstream in(path,ios::binary);
    auto &h=f.hdr;
    check(in.read((char*)&h,sizeof h) && h.magic==ExtractOutMagic && h.version==FormatVersion &&
        h.records && h.records<=4*MaxCapsules && !(h.flags & ~ExtractWantDfly) &&
        fs::file_size(path)==sizeof h+sizeof(Rec)*size_t(h.records),"bad VMO5 header or size: "+path);
    f.rows.resize(h.records);
    check(bool(in.read((char*)f.rows.data(),sizeof(Rec)*f.rows.size())),"truncated "+path);
    for(const Rec &r:f.rows){
        auto finite=[](const auto &a){return all_of(begin(a),end(a),[](auto x){
            if constexpr(is_same_v<decltype(x),float>)return isfinite(x);
            else return (x&0x7f80)!=0x7f80;
        });};
        check(finite(r.c37)&&finite(r.c41)&&finite(r.aq37)&&finite(r.aq41)&&finite(r.lat37)&&finite(r.lat41)
            &&finite(r.dfly_aq37)&&finite(r.dfly_aq41)&&finite(r.psi)&&finite(r.last_h)
            &&isfinite(r.label_logit)&&isfinite(r.rival_logit),"nonfinite extraction");
    }
    return f;
}
struct Group{
    const Rec *pos,*neg,*probe,*neutral;
    float saving=0,correctness=0;
    int triggers[4]={-1,-1,-1,-1};
};
vector<Group> groups(const File &f,const File *neg,const string &meta){
    vector<Group> out;
    if(neg){
        check(f.rows.size()==neg->rows.size()&&f.rows.size()<=MaxCapsules,"carry count mismatch");
        map<int,const Rec*> by_id;
        for(auto &r:neg->rows)check(by_id.emplace(r.meta.record_id,&r).second,"duplicate baseline");
        for(auto &r:f.rows){
            auto it=by_id.find(r.meta.record_id);
            check(it!=by_id.end() && r.meta.kind==0 && it->second->meta.kind==0,"unmatched carry pair");
            out.push_back({&r,it->second,&r,it->second});
            by_id.erase(it);
        }
        return out;
    }
    check(f.rows.size()%4==0,"expected evidence, baseline, probe, neutral quartets");
    for(size_t i=0;i<f.rows.size();i+=4){
        auto r=&f.rows[i];
        check(r->meta.kind>=1&&r->meta.kind<=5,"invalid wildcard kind");
        for(int j=1;j<4;j++)check(r[j].meta.kind==r->meta.kind,"mixed quartet");
        out.push_back({r,r+1,r+2,r+3});
        out.back().triggers[0]=r->meta.label_token;
    }
    if(meta.empty())return out;
    ifstream in(meta);
    string json((istreambuf_iterator<char>(in)),{});
    size_t at=json.find("\"groups\"");
    check(at!=string::npos,"missing groups in "+meta);
    at=json.find('[',at);
    for(auto &g:out){
        at=json.find_first_of("{]",at);
        check(at!=string::npos&&json[at]=='{',"short metadata");
        size_t end=json.find('}',at);
        check(end!=string::npos,"truncated metadata");
        string obj=json.substr(at,end-at+1);
        at=end+1;
        auto number=[&](string key,float fallback){
            auto k=obj.find("\""+key+"\"");
            if(k==string::npos)return fallback;
            k=obj.find(':',k);
            check(k!=string::npos,"invalid metadata");
            float x=stof(obj.substr(k+1));
            check(isfinite(x),"nonfinite metadata");
            return x;
        };
        check(number("first",-1)==g.pos->meta.record_id && number("kind",-1)==g.pos->meta.kind,"misaligned metadata");
        g.saving=number("think_reduction",0);
        g.correctness=number("correctness_gain",0);
        for(int t=0;t<4;t++){
            float id=number("trigger"+to_string(t),-1);
            check(id>=-1&&id<hy::VOCAB&&truncf(id)==id,"invalid trigger");
            g.triggers[t]=int(id);
        }
    }
    check(json.find_first_of("{]",at)==json.find(']',at)&&json.find(']',at)!=string::npos,"extra groups");
    return out;
}

__host__ __device__ const float *aq(const Rec &r,int s,bool dfly=false){
    return dfly?(s?r.dfly_aq41:r.dfly_aq37):(s?r.aq41:r.aq37);
}
__host__ __device__ const float *latent(const Rec &r,int s){return s?r.lat41:r.lat37;}
const float *content(const Rec &r,int s){return s?r.c41:r.c37;}
float dot(const float *x,const float *y,int n=D){return inner_product(x,x+n,y,0.f);}
float norm(const float *x,int n=D){return sqrtf(max(1.e-20f,dot(x,x,n)));}
void normalize(float *x,int n,float target=1){
    float scale=target/norm(x,n);
    for(int j=0;j<n;j++)x[j]*=scale;
}
float logistic(float x){return 1/(1+expf(-x));}
struct Bank {
    VmemBankHeader hdr;
    vector<Cap> caps;
    unique_ptr<Weights> w=make_unique<Weights>();
    Bank(int n,bool wild,bool dfly):caps(n){
        w->init_defaults();
        hdr.count=n;
        hdr.flags=w->flags=BankHasSeparateL41|BankHasRetriever|(wild?BankHasRiskHead:0)|(dfly?BankHasDflyAdapter:0);
    }
};
struct KV{ float k[D],v[D]; };
using Pair=array<KV,Sites>;
void pack(Bank &bank,const vector<Pair>& kv){
    for(auto &c:bank.caps)for(int s=0;s<Sites;s++)for(int j=0;j<D;j++){
        const auto &x=kv[c.id][s];
        check(isfinite(x.k[j])&&isfinite(x.v[j]),"nonfinite learned KV");
        (s?c.k41:c.k37)[j]=f32_to_bf16_bits(x.k[j]);
        (s?c.v41:c.v37)[j]=f32_to_bf16_bits(x.v[j]);
    }
}

template<class T> struct Device {
    T *p=nullptr; size_t bytes;
    explicit Device(size_t n,const T* src=nullptr):bytes(n*sizeof(T)){
        CU(cudaMalloc(&p,bytes));
        if(src)CU(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice));
        else zero();
    }
    Device(const Device&)=delete;
    ~Device(){cudaFree(p);}
    void zero(){CU(cudaMemset(p,0,bytes));}
    void get(T *dst){CU(cudaMemcpy(dst,p,bytes,cudaMemcpyDeviceToHost));}
};
__global__ void adam(float *x,float *grad,float *m,float *v,int n,float step,float a,float b){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    float d=grad[j];
    m[j]=.9f*m[j]+.1f*d;
    v[j]=.999f*v[j]+.001f*d*d;
    x[j]-=step*(m[j]*a/(sqrtf(v[j]*b)+1.e-8f)+.0001f*x[j]);
    grad[j]=0;
}
struct Param {
    int n;
    Device<float> x,g,m,v;
    Param(int size,const float *src):n(size),x(n,src),g(n),m(n),v(n){}
    void update(int t,float lr){
        adam<<<(n+255)/256,256>>>(x.p,g.p,m.p,v.p,n,lr,1/(1-powf(.9f,float(t))),1/(1-powf(.999f,float(t))));
        CU(cudaGetLastError());
    }
};
struct Blas{
    cublasHandle_t h;
    Blas(){check(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"cuBLAS init");}
    ~Blas(){cublasDestroy(h);}
    void mul(bool ta,bool tb,int m,int n,int k,const float *a,const float *b,float *c){
        float one=1,zero=0;
        check(cublasSgemm(h,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,
            m,n,k,&one,a,ta?k:m,b,tb?n:k,&zero,c,m)==CUBLAS_STATUS_SUCCESS,"sgemm");
    }
};
__global__ void normalize_rows(float *p,float *inv,int d){
    int i=blockIdx.x,t=threadIdx.x;
    float x=t<d?p[i*d+t]:0;
    float r=rsqrtf(hy::sum256(x*x)+1e-16f);
    if(t<d)p[i*d+t]=x*r;
    if(!t)inv[i]=r;
}
__global__ void nce(float *z,const float *utility,int n,float *loss){
    int i=blockIdx.x;
    z+=i*n;
    float total=0;
    for(int j=threadIdx.x;j<n;j+=256)total+=expf(z[j]*10.f);
    total=hy::sum256(total);
    float u=expf(utility[i]*.5f);
    if(!threadIdx.x)loss[i]=u*(logf(total)-z[i]*10.f);
    __syncthreads();
    for(int j=threadIdx.x;j<n;j+=256)z[j]=10.f*u*(expf(z[j]*10.f)/total-float(i==j))/n;
}
__global__ void norm_back(float *grad,const float *p,const float *inv){
    int i=blockIdx.x,t=threadIdx.x,j=i*C+t;
    float d=hy::sum256(t<C?grad[j]*p[j]:0.f);
    if(t<C)grad[j]=(grad[j]-p[j]*d)*inv[i];
}
__global__ void classify(const float *x,const float *label,float *w,float *grad,int d){
    int i=blockIdx.x,t=threadIdx.x;
    float y=0;
    for(int j=t;j<d;j+=256)y+=x[i*d+j]*w[j];
    float r=hy::sigmoid(hy::sum256(y)+w[d])-label[i];
    for(int j=t;j<d;j+=256)atomicAdd(grad+j,r*x[i*d+j]);
    if(!t)atomicAdd(grad+d,r);
}
void fit_head(float *w,float &bias,int d,const float *x,const Vec &labels,const Options &o){
    Device<float> y(labels.size(),labels.data());
    Param a(d+1,nullptr);
    for(int t=1;t<=o.epochs;t++){
        classify<<<unsigned(labels.size()),256>>>(x,y.p,a.x.p,a.g.p,d);
        a.update(t,o.lr);
    }
    Vec result(d+1);a.x.get(result.data());
    copy_n(result.data(),d,w);bias=result[d];
}

struct Metrics {float before=0,after=0,nce_before=0,nce_after=0;};
void retriever(Bank &bank,const vector<Group> &groups,const Options &o,bool wild,Metrics &m){
    int n=int(groups.size());
    auto &w=*bank.w;
    Vec psi(size_t(n)*(P+1)),cue(n*C),utility(n),mode(n),risk(n),hidden(size_t(n)*hy::H);
    for(int i=0;i<n;i++){
        auto &a=groups[i];
        auto &c=bank.caps[i];
        float *x=psi.data()+size_t(i)*(P+1);
        for(int j=0;j<P;j++)x[j]=bf16_bits_to_f32(a.probe->psi[j]);
        x[P]=1;
        for(int j=0;j<hy::H;j++)hidden[i*hy::H+j]=bf16_bits_to_f32(a.probe->last_h[j]);
        copy_n(c.cue_emb,C,&cue[i*C]);
        utility[i]=c.utility_score;
        mode[i]=c.kind==KindCreativePrimitive||c.kind==KindSchemaLock;
        risk[i]=c.kind==KindReflectionPulse || a.probe->rival_logit>a.probe->label_logit;
    }
    Blas blas;
    Device<float> x(psi.size(),psi.data()),y(cue.size(),cue.data()),p(n*C),inv(n),u(n,utility.data());
    Param A(C*(P+1),nullptr);
    Vec coeff=cue;
    {
        Vec gram(size_t(n)*n);
        for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
            double d=dot(&psi[i*(P+1)],&psi[j*(P+1)],P+1);
            if(i==j)d+=max(1.e-3,d*(wild?1.e-3:1.e-5));
            for(int k=0;k<j;k++)d-=double(gram[i*n+k])*gram[j*n+k];
            gram[i*n+j]=i==j?float(sqrt(max(d,1.e-8))):float(d/gram[j*n+j]);
        }
        for(int pass=0;pass<2;pass++)for(int j=0;j<n;j++){
            int i=pass?n-1-j:j;
            for(int k=0;k<C;k++){
                double z=coeff[i*C+k];
                for(int m=0;m<j;m++){
                    int l=pass?n-1-m:m;
                    z-=double(gram[pass?l*n+i:i*n+l])*coeff[l*C+k];
                }
                coeff[i*C+k]=float(z/gram[i*n+i]);
            }
        }
    }
    Device<float> init(coeff.size(),coeff.data());
    blas.mul(false,true,P+1,C,n,x.p,init.p,A.x.p);
    if(wild){
        Device<float> z(size_t(n)*n),dp(n*C),loss(n);
        for(int t=1;t<=o.epochs+1;t++){
            blas.mul(true,false,C,n,P+1,A.x.p,x.p,p.p);
            normalize_rows<<<n,256>>>(p.p,inv.p,C);
            blas.mul(true,false,n,n,C,y.p,p.p,z.p);
            nce<<<n,256>>>(z.p,u.p,n,loss.p);
            if(t==1||t>o.epochs){
                Vec losses(n);loss.get(losses.data());
                (t==1?m.nce_before:m.nce_after)=float(accumulate(losses.begin(),losses.end(),0.)/n);
            }
            if(t>o.epochs)break;
            blas.mul(false,false,C,n,n,y.p,z.p,dp.p);
            norm_back<<<n,256>>>(dp.p,p.p,inv.p);
            blas.mul(false,true,P+1,C,n,x.p,dp.p,A.g.p);
            A.update(t,o.lr*.02f);
        }
        fit_head(w.w_creative_mode,w.b_creative_mode,C,p.p,mode,o);
        Device<float> h(hidden.size(),hidden.data());
        fit_head(w.w_risk,w.b_risk,hy::H,h.p,risk,o);
    }
    Vec a(A.n);A.x.get(a.data());
    for(int j=0;j<C;j++){
        copy_n(&a[j*(P+1)],P,w.w_ret+j*P);
        w.b_ret[j]=a[j*(P+1)+P];
    }
}
vector<Pair> initialize(Bank &bank,const vector<Group>& g){
    vector<Pair> kv(g.size());
    map<int,vector<int>> skills;
    mt19937 rng(41);
    normal_distribution<float> normal;
    for(int i=0;i<int(g.size());i++){
        auto &c=bank.caps[i];
        auto &a=g[i];
        auto &p=*a.pos;
        c.id=i;c.kind=uint8_t(p.meta.kind);c.cluster_id=p.meta.flags>>16;
        c.domain_flags=DomainFact;
        for(float &x:c.cue_emb)x=normal(rng);
        normalize(c.cue_emb,C);
        for(int s=0;s<2;s++){
            auto &x=kv[i][s];
            for(int j=0;j<D;j++){
                float qsum=0.f,dlatsum=0.f;
                for(int h=0;h<G;h++){
                    qsum+=aq(*a.probe,s)[h*D+j];
                    dlatsum+=latent(p,s)[h*D+j]-latent(*a.neg,s)[h*D+j];
                }
                x.k[j]=qsum/float(G);
                x.v[j]=dlatsum/float(G)+.15f*(content(p,s)[j]-content(*a.neg,s)[j]);
            }
        }
        if(!c.kind)continue;
        float baseline=logistic(a.neg->label_logit-a.neg->rival_logit);
        c.utility_score=clamp(a.saving+a.correctness+logistic(p.label_logit-p.rival_logit)-baseline,-1.f,2.f);
        c.layer_mask=LayerAll;
        if(c.kind==KindProceduralSkill){
            c.domain_flags=DomainMathLogic;
            skills[c.cluster_id].push_back(i);
        }else if(c.kind==KindCreativePrimitive){
            c.domain_flags=DomainMotionVisual;
            c.layer_mask=LayerL37;
            c.surface_norm=baseline;
            c.compat_mask=DomainMotionVisual|DomainCodeSchema;
        }else if(c.kind==KindSchemaLock){
            c.domain_flags=DomainCodeSchema;
            c.layer_mask=LayerL41|LayerDfly4;
            copy_n(a.triggers,4,c.trigger_tokens);
        }else if(c.kind==KindReflectionPulse){
            c.domain_flags=DomainGeneral;
            c.layer_mask=LayerL37;
        }
    }
    for(auto &c:bank.caps){
        int n=0;
        for(const auto &p:bank.caps)if(p.kind==KindCreativePrimitive && p.id!=c.id){
            if(c.kind==KindSchemaLock && p.cluster_id==c.cluster_id)c.parent_id=p.id;
            if(c.kind==KindCreativePrimitive && (c.compat_mask&p.domain_flags) && n<4)c.hop_partners[n++]=p.id;
        }
    }
    const float target_norm=sqrtf(float(D));
    for(int kind_id=0;kind_id<=5;kind_id++){
        vector<int> idx;
        for(int i=0;i<int(g.size());i++)if(bank.caps[i].kind==kind_id)idx.push_back(i);
        if(idx.empty())continue;
        for(int s=0;s<2;s++){
            if(idx.size()>1){
                Vec mk(D,0.f),mv(D,0.f);
                for(int i:idx)for(int j=0;j<D;j++){
                    mk[j]+=kv[i][s].k[j];
                    mv[j]+=kv[i][s].v[j];
                }
                float inv_n=1.f/float(idx.size());
                for(int i:idx)for(int j=0;j<D;j++){
                    kv[i][s].k[j]-=.85f*mk[j]*inv_n;
                    if(kind_id!=KindProceduralSkill)
                        kv[i][s].v[j]-=.70f*mv[j]*inv_n;
                }
            }
            for(int i:idx){
                normalize(kv[i][s].k,D,target_norm);
                normalize(kv[i][s].v,D,target_norm);
            }
        }
    }
    for(auto &[cluster,idx]:skills)for(int s=0;s<2;s++){
        Vec u(D);
        for(int i:idx)for(int j=0;j<D;j++)u[j]+=kv[i][s].v[j];
        normalize(u.data(),D);
        for(int iter=0;iter<16;iter++){
            Vec t(D);
            for(int i:idx){
                auto v=kv[i][s].v;
                float d=dot(v,u.data());
                for(int j=0;j<D;j++)t[j]+=d*v[j];
            }
            normalize(t.data(),D);swap(t,u);
        }
        for(int i:idx){
            auto v=kv[i][s].v;
            float d=dot(v,u.data());
            for(int j=0;j<D;j++)v[j]=d*u[j];
        }
    }
    return kv;
}

void calibrate(Weights &w,const vector<Group>& groups,const vector<Pair>& kv,const Options &o,bool dfly){
    int n=int(groups.size());
    for(int s=0;s<2;s++)for(int h=0;h<G;h++){
        Vec match,miss;
        for(int i=0;i<n;i++){
            auto score=[&](const Rec *r,int k){return dot(aq(*r,s,dfly)+h*D,kv[k][s].k)/16;};
            auto &a=groups[i];
            match.push_back(score(a.probe,i));
            miss.push_back(score(a.neg,i));
            miss.push_back(score(a.neutral,i));
            for(int j=1;j<=min(n-1,32);j++)miss.push_back(score(a.probe,(i+j)%n));
        }
        sort(match.begin(),match.end());sort(miss.begin(),miss.end());
        float hi=match[n/20],lo=miss[miss.size()-1-miss.size()/100];
        if(hi<=lo){
            hi=match[n/2];lo=miss[miss.size()/2];
        }
        float beta=min(32.f,7.f/max(hi-lo,.05f));
        float sink=beta*(hi+lo)*.5f+o.sink;
        (dfly?w.dfly_beta:w.beta)[s][h]=beta;
        (dfly?w.dfly_sink_bias:w.sink_bias)[s][h]=sink;
        (dfly?w.dfly_head_gain:w.head_gain)[s][h]=o.gain*(dfly?.75f:1.f);
        (dfly?w.dfly_rho_clip:w.rho_clip)[s][h]=o.rho;
    }
}

struct Head{float beta,sink,gain,rho;};
__global__ void refine(const Rec *rows,const float *native,const float *params,float *kv,
                       const float *dkv,float *grad){
    int row=blockIdx.x,site=(row/2)%2;
    const Rec *r=rows+4*(row/4);
    bool value=row%2,skill=value&&r->meta.kind==KindProceduralSkill;
    int offset=row*(D+1);
    __shared__ float axis[D];
    for(int j=threadIdx.x;j<D;j+=256){
        float x=0;
        for(int h=0;h<G;h++){
            int k=h*D+j;
            x+=value?latent(r[0],site)[k]-latent(r[1],site)[k]:aq(r[2],site)[k];
        }
        axis[j]=skill?native[row*D+j]:x;
    }
    __syncthreads();
    float length=0,nlen=0;
    for(int j=threadIdx.x;j<D;j+=256){
        length+=axis[j]*axis[j];
        float nv=native[row*D+j];
        nlen+=nv*nv;
    }
    float inv=sqrtf(hy::sum256(nlen)+1.e-12f)*rsqrtf(hy::sum256(length)+1.e-12f);
    float da=0;
    for(int j=threadIdx.x;j<D;j+=256){
        int k=row*D+j;
        float basis=axis[j]*inv,diag=skill?0.f:native[k];
        if(grad){
            grad[offset+j]=dkv[k]*diag;
            da+=dkv[k]*basis;
        }else kv[k]=native[k]+params[offset+j]*diag+params[offset+D]*basis;
    }
    if(grad){
        da=hy::sum256(da);
        if(!threadIdx.x)grad[offset+D]=da;
    }
}
struct Adapter{float a[D*R],b[R*D];};
static_assert(sizeof(KV)==2*D*sizeof(float)&&sizeof(Pair)==2*sizeof(KV)&&sizeof(Head)==16);
__global__ void constrain(Head *heads,float rho){
    Head &h=heads[threadIdx.x];
    h.beta=fmaxf(h.beta,.001f);
    h.gain=fmaxf(h.gain,.001f);
    h.rho=fminf(rho,fmaxf(h.rho,rho*.1f));
}
__global__ void adapter(const float *input,const Adapter *weights,float *output,
                        const float *dy,Adapter *grad){
    int row=blockIdx.x,t=threadIdx.x;
    const auto &w=weights[row%4];
    input+=row*D;
    for(int k=0;k<R;k++){
        float v=0,d=0;
        for(int j=t;j<D;j+=256){
            v+=input[j]*w.b[k*D+j];
            if(grad)d+=dy[row*D+j]*w.a[j*R+k];
        }
        v=hy::sum256(v);
        if(grad)d=hy::sum256(d);
        for(int j=t;j<D;j+=256){
            int i=row*D+j;
            if(grad){
                atomicAdd(grad[row%4].a+j*R+k,dy[i]*v);
                atomicAdd(grad[row%4].b+k*D+j,input[j]*d);
            }else output[i]=(k?output[i]:input[j])+w.a[j*R+k]*v;
        }
    }
}
__device__ float gumbel(unsigned seed){
    seed^=seed>>16;seed*=0x7feb352du;seed^=seed>>15;seed*=0x846ca68bu;seed^=seed>>16;
    return -logf(-logf(((seed>>9)+.5f)*(1.f/8388608.f)));
}
__device__ float reduce_dot(const float *x,const float *y){
    int j=threadIdx.x;
    return hy::sum256(x[j]*y[j]+x[j+256]*y[j+256]);
}
__global__ void read_loss(const Rec *rows,int n,int step,const KV *base,const Head *target,
                          const KV *draft,const Head *draft_heads,KV *dkv,Head *dh,float *loss){
    int id=blockIdx.x/(2*G),h=blockIdx.x%G,s=(blockIdx.x/G)%2,slot=s*G+h;
    int role=blockIdx.y,t=threadIdx.x;
    if(role==2&&n==1)return;
    int cap=role==2?deranged_capsule_id(id,n):id;
    int index=2*cap+s;
    const Rec *a=rows+4*id;
    const Rec &q=a[role==1?3:role==3?1:2];
    bool dfly=draft!=nullptr;
    const KV &x=(dfly?draft:base)[index];
    const Head &head=(dfly?draft_heads:target)[slot];
    const float *query=aq(q,s,dfly)+h*D;
    const float *native=latent(q,s)+h*D;
    float ref2=reduce_dot(native,native),v2=reduce_dot(x.v,x.v)+1.e-12f;
    float score=reduce_dot(query,x.k)/16;
    unsigned seed=blockIdx.x+unsigned(step)*104729+role*98731;
    float noise=dfly?gumbel(2*seed)-gumbel(2*seed+1):0;
    float p=hy::sigmoid(head.beta*score-head.sink+noise);
    float ratio=sqrtf(ref2/v2);
    float scale=fminf(head.gain*p,head.rho*ratio);
    float desired=role==0?1.f:0.f;
    __shared__ float goal[D];
    if(dfly){
        const auto &teacher=base[index];
        Head th=target[slot];
        desired=hy::sigmoid(th.beta*reduce_dot(aq(q,s)+h*D,teacher.k)/16-th.sink+noise);
        float amp=fminf(th.gain*desired,th.rho*sqrtf(ref2/(reduce_dot(teacher.v,teacher.v)+1.e-12f)));
        for(int j=t;j<D;j+=256)goal[j]=amp*teacher.v[j];
    }else{
        for(int j=t;j<D;j+=256)goal[j]=role==0?latent(a[0],s)[h*D+j]-latent(a[1],s)[h*D+j]:0;
    }
    __syncthreads();
    float vg=reduce_dot(x.v,goal),g2=reduce_dot(goal,goal);
    float y2=scale*scale*v2,yg=scale*vg;
    float invcos=role==0&&g2>1.e-12f?rsqrtf((y2+1.e-12f)*g2):0;
    float cosine=yg*invcos;
    float mse=(y2+g2-2*yg)/D;
    float cy=2.f/D+cosine/(y2+1.e-12f),cg=-2.f/D-invcos;
    float ds=cy*scale*v2+cg*vg;
    bool clipped=head.gain*p>head.rho*ratio;
    float dz=.25f*(p-desired)+(clipped?0.f:ds*head.gain*p*(1-p));
    float dv=cy*scale*scale-(clipped?ds*scale/v2:0.f);
    for(int j=t;j<D;j+=256){
        atomicAdd(dkv[index].v+j,dv*x.v[j]+cg*scale*goal[j]);
        atomicAdd(dkv[index].k+j,dz*head.beta*query[j]/16);
    }
    if(!t){
        atomicAdd(&dh[slot].beta,dz*score);
        atomicAdd(&dh[slot].sink,-dz);
        atomicAdd(&dh[slot].gain,clipped?0.f:ds*p);
        atomicAdd(&dh[slot].rho,clipped?ds*ratio:0.f);
        float ce=-desired*logf(fmaxf(p,1.e-12f))-(1-desired)*logf(fmaxf(1-p,1.e-12f));
        loss[role*gridDim.x+blockIdx.x]=mse+(invcos?1-cosine:0)+.25f*ce;
    }
}
Metrics optimize(Bank &bank,const vector<Group>& groups,vector<Pair>& kv,const Options &o,bool dfly){
    const int n=int(groups.size());
    auto &w=*bank.w;
    vector<Head> heads(4*G);
    vector<Adapter> factors(4);
    mt19937 rng(37);normal_distribution<float> init(0,.02f);
    for(auto &f:factors)for(float &b:f.b)b=init(rng);
    for(int s=0;s<2;s++)for(int h=0;h<G;h++){
        heads[s*G+h]={w.beta[s][h],w.sink_bias[s][h],w.head_gain[s][h],w.rho_clip[s][h]};
        heads[(s+2)*G+h]={w.dfly_beta[s][h],w.dfly_sink_bias[s][h],w.dfly_head_gain[s][h],w.dfly_rho_clip[s][h]};
    }
    Device<Rec> rows(4*n,groups.front().pos);
    const int elements=4*n*D;
    Device<float> native(elements,reinterpret_cast<float*>(kv.data())),memory(elements),dkv(elements);
    Param correction(4*n*(D+1),nullptr);
    Param head((dfly?4:2)*G*4,reinterpret_cast<float*>(heads.data()));
    Param ab(8*R*D,reinterpret_cast<float*>(factors.data()));
    Device<float> draft(elements),dd(elements);
    Vec values(8*n*G);Device<float> loss(values.size());
    Metrics metrics;
    auto base=reinterpret_cast<KV*>(memory.p);
    auto h=reinterpret_cast<Head*>(head.x.p);
    auto grad=reinterpret_cast<Head*>(head.g.p);
    auto factors_gpu=reinterpret_cast<Adapter*>(ab.x.p);
    for(int t=0;t<=o.epochs;t++){
        dim3 blocks(n*2*G,4);
        dkv.zero();
        refine<<<4*n,256>>>(rows.p,native.p,correction.x.p,memory.p,nullptr,nullptr);
        read_loss<<<blocks,256>>>(rows.p,n,t,base,h,nullptr,nullptr,reinterpret_cast<KV*>(dkv.p),grad,loss.p);
        if(t==0||t==o.epochs){
            loss.get(values.data());
            (t?metrics.after:metrics.before)=float(accumulate(values.begin(),values.end(),0.)/values.size());
        }
        if(t==o.epochs)break;
        if(dfly){
            dd.zero();
            adapter<<<4*n,256>>>(memory.p,factors_gpu,draft.p,nullptr,nullptr);
            read_loss<<<blocks,256>>>(rows.p,n,t,base,h,reinterpret_cast<KV*>(draft.p),h+2*G,
                reinterpret_cast<KV*>(dd.p),grad+2*G,loss.p);
            adapter<<<4*n,256>>>(memory.p,factors_gpu,nullptr,dd.p,reinterpret_cast<Adapter*>(ab.g.p));
            ab.update(t+1,o.lr);
        }
        refine<<<4*n,256>>>(rows.p,native.p,nullptr,nullptr,dkv.p,correction.g.p);
        correction.update(t+1,o.lr);
        head.update(t+1,o.lr);
        constrain<<<1,(dfly?4:2)*G>>>(h,o.rho);
    }
    memory.get(reinterpret_cast<float*>(kv.data()));
    head.x.get(reinterpret_cast<float*>(heads.data()));
    ab.x.get(reinterpret_cast<float*>(factors.data()));
    for(int s=0;s<2;s++){
        for(int j=0;j<G;j++){
            auto a=heads[s*G+j],b=heads[(s+2)*G+j];
            w.beta[s][j]=a.beta;w.sink_bias[s][j]=a.sink;w.head_gain[s][j]=a.gain;w.rho_clip[s][j]=a.rho;
            w.dfly_beta[s][j]=b.beta;w.dfly_sink_bias[s][j]=b.sink;w.dfly_head_gain[s][j]=b.gain;w.dfly_rho_clip[s][j]=b.rho;
        }
        if(dfly){
            copy_n(factors[s*2].a,D*R,w.dfly_ak[s]);
            copy_n(factors[s*2].b,D*R,w.dfly_bk[s]);
            copy_n(factors[s*2+1].a,D*R,w.dfly_av[s]);
            copy_n(factors[s*2+1].b,D*R,w.dfly_bv[s]);
        }
    }
    check(isfinite(metrics.before)&&isfinite(metrics.after),"divergent training loss");
    return metrics;
}

Bank train(const vector<Group> &g,const Options &o,bool wild,bool dfly,Metrics &m){
    Bank bank(int(g.size()),wild,dfly);
    auto kv=initialize(bank,g);
    calibrate(*bank.w,g,kv,o,false);
    if(dfly)calibrate(*bank.w,g,kv,o,true);
    if(wild)m=optimize(bank,g,kv,o,dfly);
    pack(bank,kv);
    retriever(bank,g,o,wild,m);
    check(isfinite(m.nce_before)&&isfinite(m.nce_after),"divergent InfoNCE");
    return bank;
}
void roundtrip(const Bank &b){
    fs::path dir=fs::temp_directory_path()/("epca5-"+to_string(chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir),"temp dir collision");
    try{
        save_vmem_dir(dir,b.hdr,b.caps,*b.w);
        VmemBankHeader hdr;
        vector<Cap> caps;
        auto w=make_unique<Weights>();
        load_vmem_dir(dir,hdr,caps,*w);
        check(!memcmp(&hdr,&b.hdr,sizeof hdr)&&!memcmp(caps.data(),b.caps.data(),caps.size()*sizeof(Cap))
            && !memcmp(w.get(),b.w.get(),sizeof(Weights)),"roundtrip mismatch");
    }catch(...){fs::remove_all(dir);throw;}
    fs::remove_all(dir);
}

__global__ void gumbel_race_probe(unsigned long long seed, int pos, double temp, int *picked_t, int *picked_d) {
    // Identical logits => identical token under shared Philox2x32-10 Gumbel stream.
    hy::gumbel_race::Race bt{-CUDART_INF, -CUDART_INF_F, -1};
    hy::gumbel_race::Race bd{-CUDART_INF, -CUDART_INF_F, -1};
    const float logits[4]{1.25f, 1.10f, 0.95f, -0.40f};
    for (int tok = 0; tok < 4; ++tok) {
        auto rt = hy::gumbel_race::perturb(logits[tok], seed, pos, tok, temp);
        auto rd = hy::gumbel_race::perturb(logits[tok] + (tok == 0 ? 0.01f : 0.f), seed, pos, tok, temp);
        if (rt.score > bt.score) bt = rt;
        if (rd.score > bd.score) bd = rd;
    }
    *picked_t = bt.id;
    *picked_d = bd.id;
}

void verify_runtime_kernels(const Bank &trained) {
    // Verify virtual_mla_read kernel (RoPE invariance on aq[512..575], row_mask 1-pulse isolation, relative L2 clip)
    // and Shared-Gumbel Philox2x32-10 coupling kernel on live GPU.
    auto st = make_unique<hy::vmem::DeviceState>();
    memset(st.get(), 0, sizeof(*st));
    st->active_mask = 1u; // site 0 (L37)
    st->row_mask = 1u;    // pulse row 0 only; row 1 must stay bit-exact!
    st->count[0] = 1;
    st->alpha = 1.0f;
    st->eta = 1.0f;
    auto &wb = st->bank[0];
    for (int h = 0; h < LocalHeads; ++h) {
        wb.beta[h] = trained.w->beta[0][h];
        wb.sink[h] = trained.w->sink_bias[0][h];
        wb.gain[h] = trained.w->head_gain[0][h];
        wb.rho[h] = trained.w->rho_clip[0][h];
    }
    wb.prior[0] = 0.0f;
    for (int d = 0; d < D; ++d) {
        wb.k[0][d] = hy::B(bf16_bits_to_f32(trained.caps[0].k37[d]));
        wb.v[0][d] = hy::B(bf16_bits_to_f32(trained.caps[0].v37[d]));
    }
    Vec aq_a(2 * LocalHeads * AqStride, 0.f), aq_b(2 * LocalHeads * AqStride, 0.f);
    Vec lat_init(2 * LocalHeads * D, 0.f);
    for (int r = 0; r < 2; ++r) {
        for (int h = 0; h < LocalHeads; ++h) {
            aq_a[(r * LocalHeads + h) * AqStride + 0] = 4.0f;
            aq_b[(r * LocalHeads + h) * AqStride + 0] = 4.0f;
            for (int rp = D; rp < AqStride; ++rp)
                aq_b[(r * LocalHeads + h) * AqStride + rp] = 999.0f; // arbitrary RoPE tail must have 0 effect!
            lat_init[(r * LocalHeads + h) * D + 200] = 4.0f;
        }
    }
    Device<hy::vmem::DeviceState> d_st(1, st.get());
    Device<float> d_aqa(aq_a.size(), aq_a.data()), d_aqb(aq_b.size(), aq_b.data());
    Device<float> d_lata(lat_init.size(), lat_init.data()), d_latb(lat_init.size(), lat_init.data());
    hy::vmem::virtual_mla_read<<<2 * LocalHeads, 256>>>(d_st.p, d_aqa.p, d_lata.p, 2, 0, false);
    hy::vmem::virtual_mla_read<<<2 * LocalHeads, 256>>>(d_st.p, d_aqb.p, d_latb.p, 2, 0, false);
    CU(cudaDeviceSynchronize());
    Vec out_a(lat_init.size()), out_b(lat_init.size());
    d_lata.get(out_a.data());
    d_latb.get(out_b.data());
    // 1. Exact RoPE invariance across all 512 dims
    check(out_a == out_b, "virtual_mla_read RoPE invariance violated");
    // 2. Row 1 untouched bit-for-bit (row_mask = 1u)
    check(equal(out_a.begin() + LocalHeads * D, out_a.end(), lat_init.begin() + LocalHeads * D),
          "virtual_mla_read 1-pulse row_mask leaked into row 1");
    // 3. Row 0 moved strictly within gain * relative L2 norm clip
    float delta2 = 0.f, base2 = 0.f;
    for (int d = 0; d < D; ++d) {
        float diff = out_a[d] - lat_init[d];
        delta2 += diff * diff;
        base2 += lat_init[d] * lat_init[d];
    }
    check(delta2 > 0.f && sqrtf(delta2) <= fmaxf(1.f, wb.gain[0]) * wb.rho[0] * sqrtf(base2) + 1e-4f,
          "virtual_mla_read relative L2 norm clip failed");

    // 4. Shared-Gumbel coupling probe
    Device<int> d_pt(1), d_pd(1);
    int matches = 0;
    for (int step = 0; step < 32; ++step) {
        gumbel_race_probe<<<1, 1>>>(1214ULL, step, 0.9, d_pt.p, d_pd.p);
        int pt = -1, pd = -2;
        d_pt.get(&pt);
        d_pd.get(&pd);
        check(pt >= 0 && pt < 4 && pd >= 0 && pd < 4, "gumbel_race invalid pick");
        if (pt == pd) ++matches;
    }
    check(matches >= 30, "gumbel_race shared coupling unexpectedly diverged");
}

void self_test(){
    constexpr int N=12;
    File pos,neg,wild;
    pos.rows.resize(N);neg.rows.resize(N);wild.rows.resize(N*4);
    wild.hdr.flags=ExtractWantDfly;
    for(int i=0;i<N;i++){
        for(int role=0;role<4;role++){
            auto &r=wild.rows[i*4+role];
            bool match=role==0||role==2;
            r.meta.record_id=i*4+role;
            r.meta.kind=i<3?KindFactRelation:i<6?KindProceduralSkill:i<10?KindCreativePrimitive:i==10?KindSchemaLock:KindReflectionPulse;
            r.meta.flags=(i>=6&&i<10?(i-6)<<16:0)|role;
            r.meta.label_token=37+i;
            r.label_logit=match?2:-1;
            r.psi[i]=f32_to_bf16_bits(1);r.psi[100]=f32_to_bf16_bits(2);
            r.last_h[i]=f32_to_bf16_bits(1);
            for(int s=0;s<2;s++){
                auto c=s?r.c41:r.c37;
                c[100]=1;
                if(role==0)c[i]=4;
                if(i>=3&&i<6&&role==0)c[42]=2;
                for(int h=0;h<G;h++){
                    auto q=(s?r.aq41:r.aq37)+D*h;
                    auto draft=(s?r.dfly_aq41:r.dfly_aq37)+D*h;
                    auto lat=(s?r.lat41:r.lat37)+D*h;
                    q[i]=match?4:.1f;
                    draft[i]=match?2.7f:.3f;
                    lat[200]=4;
                    if(role==0){
                        lat[i]=.16f;
                        lat[50+s]=.12f;
                    }
                }
            }
        }
        pos.rows[i]=wild.rows[4*i];neg.rows[i]=wild.rows[4*i+1];
        for(Rec *r:{&pos.rows[i],&neg.rows[i]}){
            r->meta.kind=0;
            r->meta.record_id=i;
        }
    }
    Options o;
    Metrics m;
    auto cg=groups(pos,&neg,""),wg=groups(wild,nullptr,"");
    auto carry=train(cg,o,false,false,m);
    auto trained=train(wg,o,true,true,m);
    check(m.after<m.before,"silent loss did not decrease");
    check(m.nce_after<m.nce_before,"InfoNCE did not decrease");
    float low=1,high=0,maxclip=0;
    for(auto *b:{&carry,&trained}){
        auto &g=b==&carry?cg:wg;
        auto &w=*b->w;
        for(int i=0;i<N;i++){
            {
                Vec p(C);
                for(int j=0;j<C;j++) {
                    float x=w.b_ret[j];
                    for(int k=0;k<P;k++)x+=w.w_ret[j*P+k]*bf16_bits_to_f32(g[i].probe->psi[k]);
                    p[j]=x;
                }
                for(auto &c:b->caps)if(c.id!=i)
                    check(dot(p.data(),b->caps[i].cue_emb,C)>dot(p.data(),c.cue_emb,C),"retrieval recall@1");
            }
            for(int s=0;s<2;s++)for(int h=0;h<G;h++)for(int test=0;test<4;test++){
                auto &c=b->caps[test==1?deranged_capsule_id(i,N):i];
                auto r=test==2?g[i].neutral:test==3?g[i].neg:g[i].probe;
                float z=0,v2=0;
                for(int j=0;j<D;j++){
                    z+=aq(*r,s)[h*D+j]*bf16_bits_to_f32((s?c.k41:c.k37)[j]);
                    float v=bf16_bits_to_f32((s?c.v41:c.v37)[j]);v2+=v*v;
                }
                float p=logistic(w.beta[s][h]*z/16-w.sink_bias[s][h]);
                if(!test)low=min(low,p);else high=max(high,p);
                float native=norm(latent(*r,s)+h*D);
                float rel=min(p*w.head_gain[s][h],w.rho_clip[s][h]*native/sqrtf(v2))*sqrtf(v2)/native;
                check(isfinite(rel)&&rel<=o.rho+1.e-6f,"relative clip");
                maxclip=max(maxclip,rel);
            }
        }
        roundtrip(*b);
    }
    check(low>.80f && high<.08f && maxclip>0,"null sink separation");
    for(int s=0;s<2;s++){
        auto &w=*trained.w;
        check(dot(w.dfly_ak[s],w.dfly_ak[s],D*R)>0&&dot(w.dfly_av[s],w.dfly_av[s],D*R)>0,"untrained adapter");
    }
    verify_runtime_kernels(trained);
    cout<<"{\"loss_before\":"<<m.before<<",\"loss_after\":"<<m.after<<",\"min_matched\":"<<low
        <<",\"max_negative\":"<<high<<",\"max_relative_clip\":"<<maxclip<<",\"dfly_rank\":"<<R
        <<",\"nce_before\":"<<m.nce_before<<",\"nce_after\":"<<m.nce_after<<"}\nPASS\n";
}
int run(int argc,char **argv){
    check(argc>=2,"expected --self-test, --build-carry or --train-v5");
    string cmd=argv[1];
    if(cmd=="--self-test"&&argc==2){self_test();return 0;}
    bool wild=cmd=="--train-v5";
    check(wild||cmd=="--build-carry","invalid command");
    map<string,string> args;
    for(int i=2;i<argc;i+=2)check(i+1<argc&&args.emplace(argv[i],argv[i+1]).second,"missing or duplicate argument");
    auto take=[&](string k,string fallback=""){
        auto it=args.find(k);
        if(it==args.end())return fallback;
        string v=it->second;args.erase(it);return v;
    };
    auto numeric=[&](string k,float def){
        auto v=take(k);
        if(v.empty())return def;
        size_t end;float x=stof(v,&end);
        check(end==v.size()&&isfinite(x),"invalid "+k);return x;
    };
    Options o;
    string out=take("--out-dir"),in=take(wild?"--extract":"--pos"),negpath=wild?"":take("--neg"),meta=wild?take("--meta"):"";
    o.rho=numeric("--rho",o.rho);
    if(wild){
        float epochs=numeric("--epochs",float(o.epochs));
        check(epochs>=1&&epochs<=100000&&epochs==floorf(epochs),"invalid epochs");
        o.epochs=int(epochs);o.lr=numeric("--lr",o.lr);
    }else{
        o.gain=numeric("--gain",o.gain);o.sink=numeric("--sink",o.sink);
    }
    check(args.empty()&&!out.empty()&&!in.empty()&&(wild||!negpath.empty())&&o.rho>0&&o.rho<=.5f&&o.gain>0&&o.lr>0,"missing input/output or invalid options");
    File f=read_file(in),neg;
    if(!wild)neg=read_file(negpath);
    auto g=groups(f,wild?nullptr:&neg,meta);
    Metrics m;
    auto b=train(g,o,wild,wild&&(f.hdr.flags&ExtractWantDfly),m);
    save_vmem_dir(out,b.hdr,b.caps,*b.w);
    cout<<"{\"capsules\":"<<b.hdr.count<<",\"flags\":"<<b.hdr.flags;
    if(wild)cout<<",\"loss_before\":"<<m.before<<",\"loss_after\":"<<m.after
        <<",\"nce_before\":"<<m.nce_before<<",\"nce_after\":"<<m.nce_after;
    cout<<"}\n";
    return 0;
}
} // namespace trainer
int main(int argc,char **argv){
    try{return trainer::run(argc,argv);}
    catch(const std::exception &e){std::cerr<<"epca_v5_train: "<<e.what()<<"\n";return 1;}
}
