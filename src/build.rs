fn main() {
    println!("cargo:rerun-if-changed=src/sve.c");

    #[cfg(feature = "sve")]
    {
        let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

        if arch == "aarch64" && os == "linux" {
            cc::Build::new()
                .file("src/sve.c")
                .flag("-march=armv8.2-a+sve")
                .compile("noisy_skylines_sve");
        }
    }
}