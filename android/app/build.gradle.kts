plugins {
    id("com.android.application")
}

android {
    namespace = "com.amaane.magma"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.amaane.magma"
        minSdk = 28
        targetSdk = 35
        versionCode = 18
        versionName = "0.14.3-vfi-biocc"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    val ksPath = System.getenv("MAGMA_KEYSTORE_PATH")
    if (!ksPath.isNullOrBlank() && file(ksPath).exists()) {
        signingConfigs {
            create("release") {
                storeFile = file(ksPath)
                storePassword = System.getenv("MAGMA_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("MAGMA_KEY_ALIAS")
                keyPassword = System.getenv("MAGMA_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        getByName("release") {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            signingConfig = signingConfigs.findByName("release")
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
            keepDebugSymbols += "**/libmagma_engine.so"
        }
        resources {
            excludes += setOf(
                "META-INF/**",
                "kotlin/**",
                "DebugProbesKt.bin"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
