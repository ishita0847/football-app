import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter_image_compress/flutter_image_compress.dart';
import 'package:path_provider/path_provider.dart';

import '../models/captured_photo_info.dart';
import 'image_format_detector.dart';

/// User-safe exception thrown when a captured image cannot be normalized.
class PhotoNormalizationException implements Exception {
  const PhotoNormalizationException(this.message);

  final String message;

  @override
  String toString() => 'PhotoNormalizationException: $message';
}

/// Ensures every captured photograph is an upright, full-resolution JPEG.
///
/// - Converts non-JPEG outputs (such as iOS HEIC/HEIF) to JPEG.
/// - Bakes non-1 EXIF orientation into the pixel buffer and strips EXIF so
///   backends (e.g. OpenCV) always read upright pixels without double-rotation.
/// - Preserves full camera resolution (never downscales or upscales).
/// - Never logs image bytes, file paths, or personal data.
class PhotoNormalizer {
  const PhotoNormalizer({
    this.jpegQuality = 95,
  });

  /// JPEG encoding quality (0–100) used when conversion or rotation is needed.
  final int jpegQuality;

  /// Upper bound passed to [FlutterImageCompress] so the native encoder keeps
  /// the full captured resolution without shrinking high-megapixel photos.
  static const int _fullResolutionBound = 16000;

  /// Normalizes [rawFile] into an upright JPEG and returns its measured metrics.
  Future<CapturedPhotoInfo> normalize({
    required XFile rawFile,
    required String cameraLensLabel,
  }) async {
    final sourceFile = File(rawFile.path);
    if (!await sourceFile.exists()) {
      throw const PhotoNormalizationException(
        'Captured image file is missing. Please retake the photo.',
      );
    }

    final rawBytes = await sourceFile.readAsBytes();
    final originalSizeBytes = rawBytes.length;
    final originalFormat = ImageFormatDetector.detectFormat(rawBytes);

    final isJpeg = originalFormat == ImageFormatDetector.jpeg;
    final exifOrientation =
        isJpeg ? ImageFormatDetector.readJpegExifOrientation(rawBytes) : null;
    final rawDims =
        isJpeg ? ImageFormatDetector.readJpegDimensions(rawBytes) : null;

    final needsConversion = !isJpeg;
    final needsRotation = exifOrientation != null && exifOrientation != 1;
    final needsNormalization = needsConversion || needsRotation;

    String outputPath = rawFile.path;
    Uint8List outputBytes = rawBytes;
    var orientationBaked = false;

    if (needsNormalization) {
      final tempDir = await getTemporaryDirectory();
      final targetPath =
          '${tempDir.path}/capture_${DateTime.now().microsecondsSinceEpoch}.jpg';

      // Use the larger dimension for both bounds so a 90°/270° EXIF rotation
      // (e.g. 4032×3024 -> 3024×4032) never triggers downscaling.
      final maxDim = rawDims == null
          ? _fullResolutionBound
          : (rawDims.width > rawDims.height ? rawDims.width : rawDims.height);

      final result = await FlutterImageCompress.compressAndGetFile(
        sourceFile.absolute.path,
        targetPath,
        minWidth: maxDim,
        minHeight: maxDim,
        quality: jpegQuality,
        format: CompressFormat.jpeg,
        autoCorrectionAngle: true,
        keepExif: false,
      );

      if (result == null) {
        throw const PhotoNormalizationException(
          'Could not convert the photo to an upright JPEG. Please try again.',
        );
      }

      outputPath = result.path;
      outputBytes = await File(outputPath).readAsBytes();
      orientationBaked = true;

      // Remove the original temporary capture to avoid keeping extra copies.
      if (outputPath != rawFile.path) {
        await cleanupTempFile(rawFile.path);
      }
    }

    final finalFormat = ImageFormatDetector.detectFormat(outputBytes);
    final finalSizeBytes = outputBytes.length;

    if (finalFormat != ImageFormatDetector.jpeg) {
      throw PhotoNormalizationException(
        'Expected JPEG output but got $finalFormat. Please retake the photo.',
      );
    }

    final finalDims = ImageFormatDetector.readJpegDimensions(outputBytes) ??
        await _readDimensionsFallback(outputBytes);

    if (finalDims == null) {
      throw const PhotoNormalizationException(
        'Could not read the captured image dimensions.',
      );
    }

    return CapturedPhotoInfo(
      filePath: outputPath,
      width: finalDims.width,
      height: finalDims.height,
      format: finalFormat,
      fileSizeBytes: finalSizeBytes,
      originalFormat: originalFormat,
      originalFileSizeBytes: originalSizeBytes,
      originalWidth: rawDims?.width,
      originalHeight: rawDims?.height,
      exifOrientationBeforeFix: exifOrientation,
      orientationBaked: orientationBaked,
      cameraLensLabel: cameraLensLabel,
      capturedAt: DateTime.now(),
    );
  }

  /// Fallback dimension lookup using Flutter's native image header decoder.
  Future<({int width, int height})?> _readDimensionsFallback(
    Uint8List bytes,
  ) async {
    try {
      final buffer = await ui.ImmutableBuffer.fromUint8List(bytes);
      final descriptor = await ui.ImageDescriptor.encoded(buffer);
      final dims = (width: descriptor.width, height: descriptor.height);
      descriptor.dispose();
      buffer.dispose();
      return dims;
    } catch (_) {
      return null;
    }
  }

  /// Safely deletes a temporary captured photo file if it still exists.
  static Future<void> cleanupTempFile(String? path) async {
    if (path == null || path.isEmpty) {
      return;
    }
    try {
      final file = File(path);
      if (await file.exists()) {
        await file.delete();
      }
    } on FileSystemException {
      // Best-effort cleanup; ignore if already removed by the OS.
    }
  }
}
