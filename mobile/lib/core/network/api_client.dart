import 'dart:io';
import 'dart:typed_data';

import 'package:dio/dio.dart';

import '../../features/camera_trial/services/image_format_detector.dart';
import '../config/app_config.dart';
import 'api_error.dart';
import 'idempotency_key_generator.dart';
import 'token_storage.dart';

typedef UnauthorizedCallback = void Function(ApiError error);
typedef DelayFn = Future<void> Function(Duration duration);

/// Centralized Dio HTTP client implementing the Player Face Verification API
/// contract (`/api/v1` over HTTPS).
///
/// Responsibilities:
/// - Injects `Authorization: Bearer <token>` on every request except `/auth/login`.
/// - Attaches a UUID v4 `Idempotency-Key` on every `POST` except `/auth/login`
///   and `/auth/logout`, reusing the exact same key across retries.
/// - Parses contract error envelopes (`error.code`, `error.message`,
///   `error.details`, `error.request_id`) and `429 Retry-After`.
/// - Retries network errors, `429`, `503`, and `request_in_progress` with
///   exponential backoff at **2s, 4s, 8s** (never auto-retries other `4xx`).
/// - Handles `401` (`token_expired`) by clearing secure storage and notifying
///   the app to redirect to Login.
/// - Validates JPEG magic bytes and configurable max upload size (default 10 MB)
///   for multipart photo uploads.
/// - Never logs photos, tokens, passwords, or secrets.
class ApiClient {
  ApiClient({
    required this.config,
    required this.tokenStorage,
    this.keyGenerator = const IdempotencyKeyGenerator(),
    this.onUnauthorized,
    Dio? dio,
    DelayFn? delayFn,
  })  : _delayFn = delayFn ?? Future<void>.delayed,
        _dio = dio ??
            Dio(
              BaseOptions(
                baseUrl: config.apiBaseUrl,
                connectTimeout: config.connectTimeout,
                receiveTimeout: config.receiveTimeout,
                sendTimeout: config.sendTimeout,
                headers: const {
                  'Accept': 'application/json',
                },
                validateStatus: (status) =>
                    status != null && status >= 200 && status < 300,
              ),
            );

  static const String _loginPath = '/auth/login';
  static const String _logoutPath = '/auth/logout';

  final AppConfig config;
  final TokenStorage tokenStorage;
  final IdempotencyKeyGenerator keyGenerator;
  final UnauthorizedCallback? onUnauthorized;
  final Dio _dio;
  final DelayFn _delayFn;

  /// Updates the underlying base URL (for example when switching environments).
  void updateBaseUrl(String baseUrl) {
    _dio.options.baseUrl = AppConfig.normalizeBaseUrl(baseUrl);
  }

  Future<Response<dynamic>> get(
    String path, {
    Map<String, dynamic>? queryParameters,
    Options? options,
    CancelToken? cancelToken,
  }) {
    return _sendWithResilience(
      method: 'GET',
      path: path,
      queryParameters: queryParameters,
      options: options,
      cancelToken: cancelToken,
    );
  }

  Future<Response<dynamic>> post(
    String path, {
    Object? data,
    Map<String, dynamic>? queryParameters,
    String? idempotencyKey,
    Options? options,
    CancelToken? cancelToken,
  }) {
    return _sendWithResilience(
      method: 'POST',
      path: path,
      dataBuilder: data == null ? null : () => data,
      queryParameters: queryParameters,
      idempotencyKey: idempotencyKey,
      options: options,
      cancelToken: cancelToken,
    );
  }

  Future<Response<dynamic>> put(
    String path, {
    Object? data,
    Map<String, dynamic>? queryParameters,
    Options? options,
    CancelToken? cancelToken,
  }) {
    return _sendWithResilience(
      method: 'PUT',
      path: path,
      dataBuilder: data == null ? null : () => data,
      queryParameters: queryParameters,
      options: options,
      cancelToken: cancelToken,
    );
  }

  Future<Response<dynamic>> patch(
    String path, {
    Object? data,
    Map<String, dynamic>? queryParameters,
    Options? options,
    CancelToken? cancelToken,
  }) {
    return _sendWithResilience(
      method: 'PATCH',
      path: path,
      dataBuilder: data == null ? null : () => data,
      queryParameters: queryParameters,
      options: options,
      cancelToken: cancelToken,
    );
  }

  Future<Response<dynamic>> delete(
    String path, {
    Object? data,
    Map<String, dynamic>? queryParameters,
    Options? options,
    CancelToken? cancelToken,
  }) {
    return _sendWithResilience(
      method: 'DELETE',
      path: path,
      dataBuilder: data == null ? null : () => data,
      queryParameters: queryParameters,
      options: options,
      cancelToken: cancelToken,
    );
  }

  /// Sends a `multipart/form-data` JPEG upload after checking magic bytes and
  /// the configured maximum photo size (default 10 MB).
  ///
  /// Rebuilds [FormData] on each retry while preserving the exact same
  /// `Idempotency-Key`.
  Future<Response<dynamic>> postJpegMultipart(
    String path, {
    required List<String> filePaths,
    String fieldName = 'photos',
    Map<String, dynamic>? fields,
    String? idempotencyKey,
    CancelToken? cancelToken,
  }) async {
    if (filePaths.isEmpty) {
      throw const ApiError(
        code: ApiErrorCode.clientValidation,
        message: 'At least one JPEG photograph is required.',
        statusCode: 400,
      );
    }

    for (final filePath in filePaths) {
      await validateJpegUploadFile(filePath);
    }

    return _sendWithResilience(
      method: 'POST',
      path: path,
      idempotencyKey: idempotencyKey,
      cancelToken: cancelToken,
      options: Options(contentType: 'multipart/form-data'),
      dataBuilder: () {
        final formData = FormData();
        if (fields != null) {
          for (final entry in fields.entries) {
            formData.fields.add(MapEntry(entry.key, entry.value.toString()));
          }
        }
        for (var i = 0; i < filePaths.length; i++) {
          final filePath = filePaths[i];
          formData.files.add(
            MapEntry(
              fieldName,
              MultipartFile.fromFileSync(
                filePath,
                filename: 'photo_$i.jpg',
                contentType: DioMediaType('image', 'jpeg'),
              ),
            ),
          );
        }
        return formData;
      },
    );
  }

  /// Checks that [filePath] exists, is within [AppConfig.maxUploadBytes], and
  /// actually starts with JPEG magic bytes (not HEIC/PNG renamed to `.jpg`).
  Future<void> validateJpegUploadFile(String filePath) async {
    final file = File(filePath);
    if (!await file.exists()) {
      throw const ApiError(
        code: ApiErrorCode.clientValidation,
        message: 'Captured photo file could not be found. Please retake it.',
        statusCode: 400,
      );
    }

    final sizeBytes = await file.length();
    if (sizeBytes > config.maxUploadBytes) {
      throw ApiError(
        code: ApiErrorCode.payloadTooLarge,
        message:
            'Photo exceeds the ${config.maxUploadMb} MB limit. Please retake or compress.',
        statusCode: 413,
        details: {
          'max_bytes': config.maxUploadBytes,
          'actual_bytes': sizeBytes,
        },
      );
    }

    final headerStream = file.openRead(0, 16);
    final headerBuilder = BytesBuilder();
    await for (final chunk in headerStream) {
      headerBuilder.add(chunk);
    }
    final detected = ImageFormatDetector.detectFormat(headerBuilder.takeBytes());
    if (detected != ImageFormatDetector.jpeg) {
      throw ApiError(
        code: ApiErrorCode.unsupportedMediaType,
        message: 'Only JPEG photographs are allowed (detected: $detected).',
        statusCode: 415,
      );
    }
  }

  Future<Response<dynamic>> _sendWithResilience({
    required String method,
    required String path,
    Object? Function()? dataBuilder,
    Map<String, dynamic>? queryParameters,
    String? idempotencyKey,
    Options? options,
    CancelToken? cancelToken,
  }) async {
    final normalizedPath = _stripQuery(path);
    final isLogin = normalizedPath == _loginPath;
    final isLogout = normalizedPath == _logoutPath;
    final requiresAuth = !isLogin;
    final requiresIdempotency =
        method.toUpperCase() == 'POST' && !isLogin && !isLogout;

    final headers = <String, dynamic>{
      ...?options?.headers,
    };

    if (requiresAuth) {
      final session = await tokenStorage.readSession();
      if (session != null && session.isExpired()) {
        await tokenStorage.clear();
        const expiredError = ApiError(
          code: ApiErrorCode.tokenExpired,
          message: 'Your session has expired. Please sign in again.',
          statusCode: 401,
        );
        onUnauthorized?.call(expiredError);
        throw expiredError;
      }
      if (session != null) {
        headers['Authorization'] = 'Bearer ${session.accessToken}';
      }
    }

    if (requiresIdempotency) {
      final existing = headers['Idempotency-Key']?.toString();
      if (existing == null || existing.isEmpty) {
        headers['Idempotency-Key'] = idempotencyKey ?? keyGenerator.nextKey();
      }
    }

    final requestOptions = (options ?? Options()).copyWith(
      method: method,
      headers: headers,
    );

    final delays = config.retryBackoffDelays;
    var attempt = 0;

    while (true) {
      try {
        return await _dio.request<dynamic>(
          path,
          data: dataBuilder?.call(),
          queryParameters: queryParameters,
          options: requestOptions,
          cancelToken: cancelToken,
        );
      } on DioException catch (exception) {
        final apiError = ApiError.fromDioException(exception);

        if (apiError.isUnauthorized && requiresAuth) {
          await tokenStorage.clear();
          onUnauthorized?.call(apiError);
          throw apiError;
        }

        final canRetry = apiError.isRetryable &&
            attempt < delays.length &&
            !(cancelToken?.isCancelled ?? false);

        if (!canRetry) {
          throw apiError;
        }

        final backoff = delays[attempt];
        attempt++;
        final waitDuration =
            (apiError.retryAfter != null && apiError.retryAfter! > backoff)
                ? apiError.retryAfter!
                : backoff;
        await _delayFn(waitDuration);
      }
    }
  }

  static String _stripQuery(String path) {
    final queryIndex = path.indexOf('?');
    return queryIndex >= 0 ? path.substring(0, queryIndex) : path;
  }
}
