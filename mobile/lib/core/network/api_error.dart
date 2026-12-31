import 'package:dio/dio.dart';

/// Standard error codes defined by the API contract (`docs/api-contract.md`).
abstract final class ApiErrorCode {
  static const String badRequest = 'bad_request';
  static const String invalidCredentials = 'invalid_credentials';
  static const String tokenExpired = 'token_expired';
  static const String unauthorized = 'unauthorized';
  static const String forbidden = 'forbidden';
  static const String notFound = 'not_found';
  static const String conflict = 'conflict';
  static const String requestInProgress = 'request_in_progress';
  static const String payloadTooLarge = 'payload_too_large';
  static const String unsupportedMediaType = 'unsupported_media_type';
  static const String validationError = 'validation_error';
  static const String rateLimited = 'rate_limited';
  static const String internalError = 'internal_error';
  static const String serviceUnavailable = 'service_unavailable';
  static const String networkError = 'network_error';
  static const String clientValidation = 'client_validation';
}

/// Structured, user-safe API error matching the contract envelope:
/// ```json
/// {
///   "error": {
///     "code": "request_in_progress",
///     "message": "Please wait while the previous request finishes.",
///     "details": {},
///     "request_id": "..."
///   }
/// }
/// ```
class ApiError implements Exception {
  const ApiError({
    required this.code,
    required this.message,
    this.statusCode,
    this.details,
    this.requestId,
    this.retryAfter,
    this.isNetworkError = false,
  });

  final String code;

  /// Safe message suitable for displaying directly in the UI.
  final String message;

  final int? statusCode;
  final Map<String, dynamic>? details;
  final String? requestId;

  /// Parsed `Retry-After` duration for HTTP `429` responses (if supplied).
  final Duration? retryAfter;

  final bool isNetworkError;

  bool get isUnauthorized => statusCode == 401;

  bool get isTokenExpired =>
      statusCode == 401 && code == ApiErrorCode.tokenExpired;

  bool get isInvalidCredentials =>
      statusCode == 401 && code == ApiErrorCode.invalidCredentials;

  bool get isRequestInProgress => code == ApiErrorCode.requestInProgress;

  /// Only network errors, `429`, `503`, and `request_in_progress` are retried.
  /// Other `4xx` errors must NOT be auto-retried.
  bool get isRetryable {
    if (isNetworkError) return true;
    if (isRequestInProgress) return true;
    return statusCode == 429 || statusCode == 503;
  }

  /// Parses a [DioException] into a consistent [ApiError].
  factory ApiError.fromDioException(DioException exception) {
    final response = exception.response;
    final statusCode = response?.statusCode;
    final retryAfter = _parseRetryAfter(response?.headers.value('retry-after'));

    if (response == null) {
      return ApiError(
        code: ApiErrorCode.networkError,
        message: switch (exception.type) {
          DioExceptionType.connectionTimeout ||
          DioExceptionType.sendTimeout ||
          DioExceptionType.receiveTimeout =>
            'The server took too long to respond. Please check your connection and try again.',
          DioExceptionType.cancel => 'Request was cancelled.',
          _ =>
            'Unable to reach the server. Please check your internet connection.',
        },
        isNetworkError: exception.type != DioExceptionType.cancel,
      );
    }

    final envelope = _extractErrorEnvelope(response.data);
    final code = envelope.code ?? _defaultCodeForStatus(statusCode);
    final message = envelope.message ?? _defaultMessageForStatus(statusCode);

    return ApiError(
      code: code,
      message: message,
      statusCode: statusCode,
      details: envelope.details,
      requestId: envelope.requestId,
      retryAfter: retryAfter,
    );
  }

  static ({
    String? code,
    String? message,
    Map<String, dynamic>? details,
    String? requestId,
  }) _extractErrorEnvelope(dynamic data) {
    if (data is Map) {
      final rawError = data['error'];
      if (rawError is Map) {
        final rawDetails = rawError['details'];
        return (
          code: rawError['code']?.toString(),
          message: rawError['message']?.toString(),
          details: rawDetails is Map
              ? Map<String, dynamic>.from(rawDetails)
              : null,
          requestId: rawError['request_id']?.toString(),
        );
      }
      // Fallback for FastAPI default detail shape if encountered during mock setup.
      if (data['detail'] is String) {
        return (
          code: data['code']?.toString(),
          message: data['detail'] as String,
          details: null,
          requestId: data['request_id']?.toString(),
        );
      }
    }
    return (code: null, message: null, details: null, requestId: null);
  }

  static Duration? _parseRetryAfter(String? header) {
    if (header == null || header.trim().isEmpty) {
      return null;
    }
    final seconds = int.tryParse(header.trim());
    if (seconds != null && seconds >= 0) {
      return Duration(seconds: seconds);
    }
    // RFC 7231 HTTP-date fallback.
    try {
      final date = DateTime.parse(header.trim());
      final diff = date.difference(DateTime.now().toUtc());
      return diff.isNegative ? Duration.zero : diff;
    } catch (_) {
      return null;
    }
  }

  static String _defaultCodeForStatus(int? statusCode) {
    return switch (statusCode) {
      400 => ApiErrorCode.badRequest,
      401 => ApiErrorCode.unauthorized,
      403 => ApiErrorCode.forbidden,
      404 => ApiErrorCode.notFound,
      409 => ApiErrorCode.conflict,
      413 => ApiErrorCode.payloadTooLarge,
      415 => ApiErrorCode.unsupportedMediaType,
      422 => ApiErrorCode.validationError,
      429 => ApiErrorCode.rateLimited,
      503 => ApiErrorCode.serviceUnavailable,
      _ => ApiErrorCode.internalError,
    };
  }

  static String _defaultMessageForStatus(int? statusCode) {
    return switch (statusCode) {
      400 => 'The request could not be processed. Please check your input.',
      401 => 'Your session is no longer valid. Please sign in again.',
      403 => 'You do not have permission to perform this action.',
      404 => 'The requested record was not found.',
      409 => 'This action conflicts with an existing record or request.',
      413 => 'The uploaded photo exceeds the maximum allowed size.',
      415 => 'Only JPEG photographs are accepted.',
      422 => 'Some fields are invalid. Please review and try again.',
      429 => 'Too many requests. Please wait a moment and try again.',
      500 => 'Something went wrong on the server. Please try again shortly.',
      503 => 'The service is temporarily unavailable. Please wait and try again.',
      _ => 'An unexpected error occurred. Please try again.',
    };
  }

  @override
  String toString() =>
      'ApiError(status: $statusCode, code: $code, requestId: $requestId)';
}
