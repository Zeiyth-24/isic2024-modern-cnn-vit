plugins { id("com.android.application") version "9.1.0" }
android {
    namespace = "id.dermatriage.research"
    compileSdk = 36
    defaultConfig {
        applicationId = "id.dermatriage.research"
        minSdk = 28
        targetSdk = 36
        versionCode = 5
        versionName = "0.5"
        ndk { abiFilters += "arm64-v8a" }
    }
    androidResources { noCompress += "onnx" }
}
dependencies { implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0") }
