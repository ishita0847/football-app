/// Environment-driven application configuration.
///
/// Pass values at build/run time using `--dart-define`:
/// ```bash
/// flutter run \
///   --dart-define=API_BASE_URL=https://your-service.onrender.com \
///   --dart-define=USE_LOCAL_MOCKS=false
/// ```
///
/// Never embed secrets, API keys, or service-role credentials here.
class AppConfig {
  const AppConfig({
    required this.apiBaseUrl,
    required this.useLocalMocks,
    required this.maxUploadBytes,
    this.pollInterval = const Duration(seconds: 3),
    this.retryBackoffDelays = const [
      Duration(seconds: 2),
      Duration(seconds: 4),
      Duration(seconds: 8),
    ],
    this.connectTimeout = const Duration(seconds: 20),
    this.receiveTimeout = const Duration(seconds: 30),
    this.sendTimeout = const Duration(seconds: 60),
    this.defaultPageLimit = 20,
    this.maxPageLimit = 100,
    this.maxPlayersPerTeam = 20,
  });

  static const String apiPathPrefix = '/api/v1';

  /// Default base URL supplied at compile time via `--dart-define=API_BASE_URL=...`.
  static const String envApiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: '',
  );

  /// Whether to default to local in-app mock services.
  ///
  /// Defaults to `true` when `API_BASE_URL` is omitted, or `false` when
  /// `API_BASE_URL` is provided (can be overridden with `USE_LOCAL_MOCKS`).
  static const String _envUseLocalMocks = String.fromEnvironment(
    'USE_LOCAL_MOCKS',
    defaultValue: '',
  );

  /// Configurable max photo upload size in MB (defaults to 10 MB per contract).
  static const int _envMaxUploadMb = int.fromEnvironment(
    'MAX_UPLOAD_MB',
    defaultValue: 10,
  );

  factory AppConfig.fromEnvironment() {
    final normalizedUrl = normalizeBaseUrl(envApiBaseUrl);
    final useMocks = _envUseLocalMocks.isNotEmpty
        ? _envUseLocalMocks.toLowerCase() == 'true'
        : normalizedUrl.isEmpty;

    final clampedMb = _envMaxUploadMb < 1 ? 10 : _envMaxUploadMb;

    return AppConfig(
      apiBaseUrl: normalizedUrl,
      useLocalMocks: useMocks,
      maxUploadBytes: clampedMb * 1024 * 1024,
    );
  }

  /// Base URL normalized to include `/api/v1` with no trailing slash.
  final String apiBaseUrl;

  /// When `true`, all services use local in-app mock data.
  /// When `false`, auth/admin/teams/players call [apiBaseUrl] directly.
  final bool useLocalMocks;

  /// Maximum allowed JPEG size per uploaded photo (default: 10 MB).
  final int maxUploadBytes;

  /// Polling interval for `GET /verifications/{id}` while status is `processing`.
  final Duration pollInterval;

  /// Backoff schedule for auto-retried requests: 2s, 4s, 8s.
  final List<Duration> retryBackoffDelays;

  final Duration connectTimeout;
  final Duration receiveTimeout;
  final Duration sendTimeout;

  final int defaultPageLimit;
  final int maxPageLimit;
  final int maxPlayersPerTeam;

  int get maxUploadMb => (maxUploadBytes / (1024 * 1024)).round();

  bool get hasRemoteBaseUrl => apiBaseUrl.isNotEmpty;

  bool get isSecureBaseUrl => apiBaseUrl.startsWith('https://');

  /// Normalizes a server origin or versioned URL into `<origin>/api/v1`.
  static String normalizeBaseUrl(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) {
      return '';
    }
    var cleaned = trimmed.endsWith('/')
        ? trimmed.substring(0, trimmed.length - 1)
        : trimmed;
    if (!cleaned.endsWith(apiPathPrefix)) {
      cleaned = '$cleaned$apiPathPrefix';
    }
    return cleaned;
  }

  AppConfig copyWith({
    String? apiBaseUrl,
    bool? useLocalMocks,
    int? maxUploadBytes,
  }) {
    return AppConfig(
      apiBaseUrl: apiBaseUrl == null
          ? this.apiBaseUrl
          : normalizeBaseUrl(apiBaseUrl),
      useLocalMocks: useLocalMocks ?? this.useLocalMocks,
      maxUploadBytes: maxUploadBytes ?? this.maxUploadBytes,
      pollInterval: pollInterval,
      retryBackoffDelays: retryBackoffDelays,
      connectTimeout: connectTimeout,
      receiveTimeout: receiveTimeout,
      sendTimeout: sendTimeout,
      defaultPageLimit: defaultPageLimit,
      maxPageLimit: maxPageLimit,
      maxPlayersPerTeam: maxPlayersPerTeam,
    );
  }
}
