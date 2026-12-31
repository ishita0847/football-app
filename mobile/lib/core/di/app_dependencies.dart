import 'package:flutter/material.dart';

import '../../services/admin_service.dart';
import '../../services/auth_service.dart';
import '../../services/mock/mock_admin_service.dart';
import '../../services/mock/mock_auth_service.dart';
import '../../services/mock/mock_seed_data.dart';
import '../../services/player_service.dart';
import '../../services/verification_service.dart';
import '../config/app_config.dart';
import '../network/api_client.dart';
import '../network/idempotency_key_generator.dart';
import '../network/token_storage.dart';
import '../session/session_controller.dart';

/// Central service locator / dependency container for the mobile app.
///
/// Holds the runtime toggle between **Local In-App Mocks** and Zoya's
/// **Render HTTPS mock server** (`API_BASE_URL`).
class AppDependencies extends ChangeNotifier {
  AppDependencies({
    required AppConfig initialConfig,
    TokenStorage? tokenStorage,
    GlobalKey<NavigatorState>? navigatorKey,
  })  : _config = initialConfig,
        tokenStorage = tokenStorage ?? SecureTokenStorage(),
        navigatorKey = navigatorKey ?? GlobalKey<NavigatorState>(),
        session = SessionController(),
        idempotencyKeys = const IdempotencyKeyGenerator(),
        _seed = MockSeedData() {
    apiClient = ApiClient(
      config: _config,
      tokenStorage: this.tokenStorage,
      keyGenerator: idempotencyKeys,
      onUnauthorized: _onUnauthorized,
    );
    _rebuildServices();
  }

  final TokenStorage tokenStorage;
  final GlobalKey<NavigatorState> navigatorKey;
  final SessionController session;
  final IdempotencyKeyGenerator idempotencyKeys;
  final MockSeedData _seed;

  AppConfig _config;
  late final ApiClient apiClient;

  late AuthService authService;
  late AdminService adminService;
  late PlayerService playerService;
  late VerificationService verificationService;

  AppConfig get config => _config;
  bool get useLocalMocks => _config.useLocalMocks;

  /// Callback set by `app.dart` so a `401` redirects immediately to Login.
  VoidCallback? onRedirectToLogin;

  void _onUnauthorized(dynamic error) {
    session.handleUnauthorized(error);
    onRedirectToLogin?.call();
  }

  void _rebuildServices() {
    if (_config.useLocalMocks) {
      authService = MockAuthService(tokenStorage: tokenStorage);
      adminService = MockAdminService(seed: _seed);
    } else {
      authService = HttpAuthService(
        client: apiClient,
        tokenStorage: tokenStorage,
      );
      adminService = HttpAdminService(client: apiClient);
    }

    // Remaining endpoints stay on clearly labeled local mock adapters until
    // Zoya deploys their live backend routes.
    playerService = MockPlayerService(seed: _seed);
    verificationService = MockVerificationService(seed: _seed);
  }

  /// Toggles between local in-app mocks and the remote HTTPS server at runtime.
  Future<void> switchEnvironment({
    required bool useLocalMocks,
    String? remoteBaseUrl,
  }) async {
    final nextUrl = remoteBaseUrl ?? _config.apiBaseUrl;
    _config = _config.copyWith(
      useLocalMocks: useLocalMocks,
      apiBaseUrl: nextUrl,
    );
    apiClient.updateBaseUrl(_config.apiBaseUrl);
    await tokenStorage.clear();
    session.clearSession();
    _rebuildServices();
    notifyListeners();
  }

  @override
  void dispose() {
    session.dispose();
    super.dispose();
  }
}

/// Exposes [AppDependencies] down the widget tree without extra packages.
class AppScope extends InheritedNotifier<AppDependencies> {
  const AppScope({
    super.key,
    required AppDependencies dependencies,
    required super.child,
  }) : super(notifier: dependencies);

  static AppDependencies of(BuildContext context) {
    final scope = context.dependOnInheritedWidgetOfExactType<AppScope>();
    assert(scope != null, 'AppScope not found in widget tree');
    return scope!.notifier!;
  }
}
