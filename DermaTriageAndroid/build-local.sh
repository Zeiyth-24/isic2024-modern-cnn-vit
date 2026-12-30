#!/bin/bash
set -eu
cd "$(dirname "$0")"
studio="/Applications/Android Studio.app/Contents"
export JAVA_HOME="$studio/jbr/Contents/Home"
sdk="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export PATH="$JAVA_HOME/bin:$sdk/build-tools/36.0.0:$PATH"
kt="$studio/plugins/Kotlin/kotlinc"
platform="$sdk/platforms/android-29/android.jar"
src=app/src/main
aar="${1:-$HOME/Downloads/onnxruntime-android-1.20.0.jar}"
mkdir -p build/lib/arm64-v8a demo "$src/assets"
for asset in isic2024_vision.onnx model_meta.json; do
  cp "../web/models/$asset" "$src/assets/$asset"
done
unzip -p "$aar" classes.jar > build/runtime.jar
unzip -jo "$aar" 'jni/arm64-v8a/*.so' -d build/lib/arm64-v8a
"$kt/bin/kotlinc" "$src/java" -classpath "$platform:build/runtime.jar" -jvm-target 1.8 -d build/app.jar
d8 --min-api 28 --lib "$platform" --output build build/app.jar build/runtime.jar "$kt/lib/kotlin-stdlib.jar"
sed 's/<manifest /<manifest package="id.dermatriage.research" /' "$src/AndroidManifest.xml" > build/AndroidManifest.xml
aapt2 compile --dir "$src/res" -o build/resources.zip
aapt2 link -I "$platform" --manifest build/AndroidManifest.xml --min-sdk-version 28 --target-sdk-version 29 -A "$src/assets" -0 onnx -o build/base.apk build/resources.zip
cd build
zip -q base.apk classes*.dex lib/arm64-v8a/*.so
zipalign -f 4 base.apk aligned.apk
if [ ! -e debug.jks ]; then
  keytool -genkeypair -keystore debug.jks -alias androiddebugkey -storepass android -keypass android -keyalg RSA -keysize 2048 -validity 3650 -dname "CN=Android Debug,O=Android,C=US"
fi
apksigner sign --ks debug.jks --ks-pass pass:android --out DermaTriageTest.apk aligned.apk
apksigner verify --verbose DermaTriageTest.apk
aapt dump badging DermaTriageTest.apk | head -12
cp DermaTriageTest.apk ../demo/
