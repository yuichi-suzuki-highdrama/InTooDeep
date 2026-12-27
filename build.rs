fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // The tokenizer's native regex library can export symbols on Windows.
    // An executable needs neither an import library nor an export file.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg=/NOIMPLIB");
        println!("cargo:rustc-link-arg=/NOEXP");
    }
}
