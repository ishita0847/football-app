import '../../core/network/token_storage.dart';
import '../../domain/models/models.dart';
import '../auth_service.dart';

/// **[LOCAL MOCK ADAPTER]** for offline UI walkthroughs without hitting Render.
///
/// Use any password; the email prefix picks the simulated role:
/// - `admin@...` → Admin
/// - `registrar@...` → Registrar
/// - anything else → Referee
class MockAuthService implements AuthService {
  MockAuthService({required TokenStorage tokenStorage})
      : _tokenStorage = tokenStorage;

  final TokenStorage _tokenStorage;
  User? _currentUser;

  @override
  Future<LoginResponse> login({
    required String email,
    required String password,
  }) async {
    await Future<void>.delayed(const Duration(milliseconds: 250));
    final lower = email.trim().toLowerCase();
    final role = lower.startsWith('admin')
        ? UserRole.admin
        : lower.startsWith('registrar')
            ? UserRole.registrar
            : UserRole.referee;

    final now = DateTime.now().toUtc();
    final user = User(
      id: '00000000-0000-4000-8000-00000000000${role.index + 1}',
      name: 'Demo ${role.label}',
      email: lower.isEmpty ? '${role.apiValue}@mock.local' : lower,
      role: role,
      status: 'active',
      createdAt: now,
    );
    _currentUser = user;
    final expiresAt = now.add(const Duration(hours: 8));
    final token = 'mock-session-token-${role.apiValue}';
    await _tokenStorage.saveSession(accessToken: token, expiresAt: expiresAt);

    return LoginResponse(
      accessToken: token,
      tokenType: 'bearer',
      expiresAt: expiresAt,
      user: user,
    );
  }

  @override
  Future<void> logout() async {
    _currentUser = null;
    await _tokenStorage.clear();
  }

  @override
  Future<User> getCurrentUser() async {
    return _currentUser ??
        User(
          id: '00000000-0000-4000-8000-000000000003',
          name: 'Demo Referee',
          email: 'referee@mock.local',
          role: UserRole.referee,
          status: 'active',
          createdAt: DateTime.now().toUtc(),
        );
  }
}
