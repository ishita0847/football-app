import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../models/captured_photo_info.dart';
import '../services/photo_normalizer.dart';
import '../widgets/photo_metrics_card.dart';

/// Stage 1 camera trial screen.
///
/// Captures a full-resolution in-app photograph, ensures it is a correctly
/// rotated JPEG (converting HEIC on iOS if needed), and displays its width,
/// height, format, and file size in MB.
///
/// No gallery upload, video recording, backend calls, or face recognition.
class CameraTrialScreen extends StatefulWidget {
  const CameraTrialScreen({super.key});

  @override
  State<CameraTrialScreen> createState() => _CameraTrialScreenState();
}

class _CameraTrialScreenState extends State<CameraTrialScreen>
    with WidgetsBindingObserver {
  final PhotoNormalizer _normalizer = const PhotoNormalizer();

  List<CameraDescription> _cameras = const [];
  int _selectedCameraIndex = 0;
  CameraController? _controller;

  bool _isInitializing = true;
  bool _isCapturing = false;
  String? _errorMessage;
  CapturedPhotoInfo? _capturedPhoto;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initializeCameras();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _disposeController();
    _cleanupCurrentPhoto(evictCache: true);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return;
    }

    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _disposeController();
      if (mounted) {
        setState(() {});
      }
    } else if (state == AppLifecycleState.resumed && _capturedPhoto == null) {
      _startCamera(_selectedCameraIndex);
    }
  }

  Future<void> _disposeController() async {
    final controller = _controller;
    _controller = null;
    if (controller != null) {
      await controller.dispose();
    }
  }

  void _cleanupCurrentPhoto({bool evictCache = false}) {
    final path = _capturedPhoto?.filePath;
    if (path == null) {
      return;
    }
    if (evictCache) {
      FileImage(File(path)).evict();
    }
    PhotoNormalizer.cleanupTempFile(path);
  }

  Future<void> _initializeCameras() async {
    if (mounted) {
      setState(() {
        _isInitializing = true;
        _errorMessage = null;
      });
    }

    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        if (mounted) {
          setState(() {
            _isInitializing = false;
            _errorMessage = 'No camera was found on this device.';
          });
        }
        return;
      }

      final backIndex = cameras.indexWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
      );
      _cameras = cameras;
      _selectedCameraIndex = backIndex >= 0 ? backIndex : 0;
      await _startCamera(_selectedCameraIndex);
    } on CameraException catch (e) {
      if (mounted) {
        setState(() {
          _isInitializing = false;
          _errorMessage = _friendlyCameraError(e);
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _isInitializing = false;
          _errorMessage = 'Unable to access the camera. Please try again.';
        });
      }
    }
  }

  Future<void> _startCamera(int index) async {
    if (_cameras.isEmpty) {
      return;
    }

    setState(() {
      _isInitializing = true;
      _errorMessage = null;
    });

    await _disposeController();

    final controller = CameraController(
      _cameras[index],
      ResolutionPreset.max,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    try {
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _controller = controller;
        _selectedCameraIndex = index;
        _isInitializing = false;
      });
    } on CameraException catch (e) {
      await controller.dispose();
      if (mounted) {
        setState(() {
          _isInitializing = false;
          _errorMessage = _friendlyCameraError(e);
        });
      }
    } catch (_) {
      await controller.dispose();
      if (mounted) {
        setState(() {
          _isInitializing = false;
          _errorMessage = 'Failed to start camera preview. Please try again.';
        });
      }
    }
  }

  String _friendlyCameraError(CameraException error) {
    return switch (error.code) {
      'CameraAccessDenied' ||
      'CameraAccessDeniedWithoutPrompt' ||
      'CameraAccessRestricted' =>
        'Camera permission is denied. Enable camera access in your device settings and tap Retry.',
      _ =>
        'Camera error (${error.code}). Please make sure no other app is using the camera and tap Retry.',
    };
  }

  String _lensLabel(CameraLensDirection direction) {
    return switch (direction) {
      CameraLensDirection.back => 'Rear',
      CameraLensDirection.front => 'Front',
      CameraLensDirection.external => 'External',
    };
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2 || _isCapturing || _isInitializing) {
      return;
    }
    final nextIndex = (_selectedCameraIndex + 1) % _cameras.length;
    await _startCamera(nextIndex);
  }

  Future<void> _capturePhoto() async {
    final controller = _controller;
    if (controller == null ||
        !controller.value.isInitialized ||
        _isCapturing ||
        controller.value.isTakingPicture) {
      return;
    }

    setState(() {
      _isCapturing = true;
      _errorMessage = null;
    });

    try {
      final rawFile = await controller.takePicture();
      final lensLabel = _lensLabel(controller.description.lensDirection);
      final info = await _normalizer.normalize(
        rawFile: rawFile,
        cameraLensLabel: lensLabel,
      );

      if (!mounted) {
        await PhotoNormalizer.cleanupTempFile(info.filePath);
        return;
      }

      // Pause live camera while reviewing the captured photo.
      await _disposeController();

      setState(() {
        _capturedPhoto = info;
        _isCapturing = false;
      });
    } on PhotoNormalizationException catch (e) {
      if (mounted) {
        setState(() {
          _isCapturing = false;
          _errorMessage = e.message;
        });
      }
    } on CameraException catch (e) {
      if (mounted) {
        setState(() {
          _isCapturing = false;
          _errorMessage = _friendlyCameraError(e);
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _isCapturing = false;
          _errorMessage = 'Could not capture the photo. Please try again.';
        });
      }
    }
  }

  Future<void> _retake() async {
    _cleanupCurrentPhoto(evictCache: true);
    setState(() {
      _capturedPhoto = null;
      _errorMessage = null;
    });
    await _startCamera(_selectedCameraIndex);
  }

  @override
  Widget build(BuildContext context) {
    final capturedPhoto = _capturedPhoto;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Camera Trial'),
        actions: [
          if (capturedPhoto == null && _cameras.length > 1)
            IconButton(
              onPressed: _isCapturing || _isInitializing ? null : _switchCamera,
              tooltip: 'Switch camera',
              icon: const Icon(Icons.cameraswitch_outlined),
            ),
        ],
      ),
      body: SafeArea(
        child: capturedPhoto != null
            ? _buildReviewView(capturedPhoto)
            : _buildCameraView(),
      ),
    );
  }

  Widget _buildCameraView() {
    final controller = _controller;
    final theme = Theme.of(context);

    if (_errorMessage != null && (controller == null || !controller.value.isInitialized)) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.no_photography_outlined,
                size: 56,
                color: theme.colorScheme.error,
              ),
              const SizedBox(height: 16),
              Text(
                _errorMessage!,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodyLarge,
              ),
              const SizedBox(height: 20),
              FilledButton.icon(
                onPressed: _initializeCameras,
                icon: const Icon(Icons.refresh),
                label: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    if (_isInitializing || controller == null || !controller.value.isInitialized) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 16),
            Text('Starting camera…'),
          ],
        ),
      );
    }

    return Column(
      children: [
        if (_errorMessage != null)
          MaterialBanner(
            content: Text(_errorMessage!),
            backgroundColor: theme.colorScheme.errorContainer,
            actions: [
              TextButton(
                onPressed: () => setState(() => _errorMessage = null),
                child: const Text('Dismiss'),
              ),
            ],
          ),
        Expanded(
          child: Container(
            width: double.infinity,
            color: Colors.black,
            child: Stack(
              alignment: Alignment.center,
              children: [
                CameraPreview(controller),
                if (_isCapturing)
                  const ColoredBox(
                    color: Colors.black54,
                    child: Center(
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          CircularProgressIndicator(color: Colors.white),
                          SizedBox(height: 12),
                          Text(
                            'Processing full-res JPEG…',
                            style: TextStyle(color: Colors.white),
                          ),
                        ],
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 16, 24, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                'Stage 1 trial · In-app only · Full resolution (${_lensLabel(controller.description.lensDirection)})',
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: 14),
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: _isCapturing ? null : _capturePhoto,
                  style: FilledButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 16),
                  ),
                  icon: const Icon(Icons.camera_alt),
                  label: Text(
                    _isCapturing ? 'Capturing…' : 'Capture Photo',
                    style: const TextStyle(fontSize: 16),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildReviewView(CapturedPhotoInfo info) {
    final file = File(info.filePath);

    return Column(
      children: [
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                ClipRRect(
                  borderRadius: BorderRadius.circular(16),
                  child: Container(
                    color: Colors.black,
                    constraints: const BoxConstraints(maxHeight: 420),
                    child: Image.file(
                      file,
                      fit: BoxFit.contain,
                      errorBuilder: (context, error, stackTrace) =>
                          const SizedBox(
                        height: 220,
                        child: Center(
                          child: Text(
                            'Unable to display captured image.',
                            style: TextStyle(color: Colors.white),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                PhotoMetricsCard(info: info),
                const SizedBox(height: 12),
                Text(
                  'Temporary local preview only. Retaking or closing this screen deletes the photo.',
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                        color: Theme.of(context).colorScheme.onSurfaceVariant,
                      ),
                ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
          child: SizedBox(
            width: double.infinity,
            child: OutlinedButton.icon(
              onPressed: _retake,
              style: OutlinedButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
              icon: const Icon(Icons.replay),
              label: const Text('Retake Photo'),
            ),
          ),
        ),
      ],
    );
  }
}
