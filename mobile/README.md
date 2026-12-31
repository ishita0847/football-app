# Player Face Verification App — Mobile (`mobile/`)

Flutter mobile client targeting **Android** and **iOS** from a single codebase.

> **Stage 1 scope:** Setup & camera trial only. No backend calls, no face recognition, no gallery uploads, no video recording, no offline matching, no payments, and no player self-registration.

## Folder Structure

```text
mobile/
  android/                     # Android project (CAMERA permission configured)
  ios/                         # iOS project (NSCameraUsageDescription configured)
  lib/
    main.dart                  # App entry point
    app.dart                   # MaterialApp and theme wiring
    core/theme/app_theme.dart  # Material 3 light/dark theme
    features/camera_trial/
      models/captured_photo_info.dart
      services/image_format_detector.dart
      services/photo_normalizer.dart
      screens/camera_trial_screen.dart
      widgets/photo_metrics_card.dart
  test/
    image_format_detector_test.dart
    widget_test.dart
```

## Permissions

- **Android** (`android/app/src/main/AndroidManifest.xml`): `android.permission.CAMERA` (no microphone or gallery/storage permissions).
- **iOS** (`ios/Runner/Info.plist`): `NSCameraUsageDescription` (no microphone or photo library permissions).

## What the Camera Trial Screen Does

1. Captures a full-resolution still photo inside the app (`ResolutionPreset.max`, `enableAudio: false`).
2. Checks the real file format from magic bytes (`JPEG`, `HEIC`, `PNG`, `WEBP`).
3. If the camera returns a non-JPEG format (e.g., HEIC on iOS) or a JPEG with a non-1 EXIF orientation tag, converts/rotates it to an upright JPEG (`quality: 95`, `autoCorrectionAngle: true`, `keepExif: false`) while keeping full resolution.
4. Displays **Width × Height**, **File format** (showing conversions like `HEIC → JPEG`), **File size in MB**, and **Orientation** status, with a **Copy** button for sharing metrics (without file paths or image data).
5. Deletes temporary capture files on retake or screen dispose.

## Local Development Commands

```bash
cd mobile
flutter pub get
flutter analyze
flutter test
```

## Testing on Real Devices

### Android
1. Enable **Developer Options** and **USB Debugging** on the Android phone.
2. Connect via USB and confirm `flutter devices` lists the phone.
3. Run `flutter run` inside `mobile/`.
4. Grant camera permission when prompted.
5. Capture photos in **portrait** and **landscape** (rear and front cameras).
6. Verify the preview is upright, format is `JPEG`, and tap **Copy** to record width, height, and MB size.
7. Deny camera permission in Android Settings once and verify the app shows the friendly retry message without crashing.

### iOS (requires a Mac with Xcode)
1. Clone/pull the repo on a Mac with **Xcode** and **CocoaPods** installed.
2. Run `cd mobile && flutter pub get && cd ios && pod install`.
3. Open `mobile/ios/Runner.xcworkspace` in Xcode.
4. Select the **Runner** target → **Signing & Capabilities** → check **Automatically manage signing**, choose your Apple ID team (free or paid), and set a unique **Bundle Identifier** if needed.
5. Connect a physical iPhone via USB, enable **Developer Mode** on the iPhone (`Settings → Privacy & Security → Developer Mode`), and trust the Mac.
6. Run `flutter run` (or run from Xcode). With a free Apple account, the app installs on up to 3 iPhones and expires after **7 days** (reinstall before each test/match).
7. Grant camera permission using the prompt from `NSCameraUsageDescription`.
8. Capture photos in **portrait** and **landscape** (rear and front cameras) and tap **Copy** to share width, height, format (and whether `HEIC → JPEG` conversion occurred), and MB size.
