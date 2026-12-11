plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.amaane.magma"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.amaane.magma"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0-m0"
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
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}
