fn main() {
    println!("cargo:rerun-if-changed=src/metal/roformer_metal.m");
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        use std::path::PathBuf;
        use std::process::Command;

        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let obj = out_dir.join("roformer_metal.o");
        let lib = out_dir.join("libroformer_metal.a");

        let status = Command::new("clang")
            .args([
                "-c",
                "-O3",
                "-fobjc-arc",
                "-fno-exceptions",
                "-mmacosx-version-min=11.0",
                "-x",
                "objective-c++",
                "-std=c++17",
                "src/metal/roformer_metal.m",
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("failed to invoke clang");
        assert!(status.success(), "clang failed to compile roformer_metal.m");

        let status = Command::new("ar")
            .args(["rcs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed to archive libroformer_metal.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=roformer_metal");
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=objc");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
