import '../core/network/api_client.dart';
import '../core/network/token_storage.dart';
import '../domain/models/models.dart';

/// Auth endpoints (`POST /auth/login`, `POST /auth/logout`, `GET /auth/me`).
abstract class AuthService {
  Future<LoginResponse> login({
    required String email,
    required String password,
  });

  Future<void> logout();

  Future<User> getCurrentUser();
}

/// Real HTTP implementation targeting Zoya's `/api/v1` FastAPI server.
class HttpAuthService implements AuthService {
  const HttpAuthService({
    required ApiClient client,
    required TokenStorage tokenStorage,
  })  : _client = client,
        _tokenStorage = tokenStorage;

  final ApiClient _client;
  final TokenStorage _tokenStorage;

  @override
  Future<LoginResponse> login({
    required String email,
    required String password,
  }) async {
    final response = await _client.post(
      '/auth/login',
      data: {
        'email': email.trim(),
        'password': password,
      },
    );
    final payload = Map<String, dynamic>.from(response.data as Map);
    final loginResponse = LoginResponse.fromJson(payload);
    await _tokenStorage.saveSession(
      accessToken: loginResponse.accessToken,
      expiresAt: loginResponse.expiresAt,
    );
    return loginResponse;
  }

  @override
  Future<void> logout() async {
    try {
      await _client.post('/auth/logout');
    } finally {
      await _tokenStorage.clear();
    }
  }

  @override
  Future<User> getCurrentUser() async {
    final response = await _client.get('/auth/me');
    return User.fromJson(Map<String, dynamic>.from(response.data as Map));
  }
}
