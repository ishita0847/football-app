import 'package:flutter_secure_storage/flutter_secure_storage.dart';

/// Persisted session credentials stored securely on device.
///
/// Never log [accessToken].
class StoredSession {
  const StoredSession({
    required this.accessToken,
    required this.expiresAt,
  });

  final String accessToken;
  final DateTime expiresAt;

  bool isExpired({DateTime? now}) {
    final current = (now ?? DateTime.now()).toUtc();
    return !expiresAt.toUtc().isAfter(current);
  }

  @override
  String toString() => 'StoredSession(expiresAt: ${expiresAt.toIso8601String()})';
}

/// Abstract token storage so production uses encrypted keystore/keychain and
/// unit tests can run cleanly with [InMemoryTokenStorage].
abstract class TokenStorage {
  Future<void> saveSession({
    required String accessToken,
    required DateTime expiresAt,
  });

  Future<StoredSession?> readSession();

  Future<void> clear();
}

/// Production token store backed by `flutter_secure_storage`.
class SecureTokenStorage implements TokenStorage {
  SecureTokenStorage({FlutterSecureStorage? storage})
      : _storage = storage ??
            const FlutterSecureStorage(
              aOptions: AndroidOptions(),
              iOptions: IOSOptions(
                accessibility: KeychainAccessibility.first_unlock_this_device,
              ),
            );

  static const String _accessTokenKey = 'auth.access_token';
  static const String _expiresAtKey = 'auth.expires_at';

  final FlutterSecureStorage _storage;

  @override
  Future<void> saveSession({
    required String accessToken,
    required DateTime expiresAt,
  }) async {
    await _storage.write(key: _accessTokenKey, value: accessToken);
    await _storage.write(
      key: _expiresAtKey,
      value: expiresAt.toUtc().toIso8601String(),
    );
  }

  @override
  Future<StoredSession?> readSession() async {
    final token = await _storage.read(key: _accessTokenKey);
    final rawExpiry = await _storage.read(key: _expiresAtKey);
    if (token == null || token.isEmpty || rawExpiry == null || rawExpiry.isEmpty) {
      return null;
    }
    final expiresAt = DateTime.tryParse(rawExpiry);
    if (expiresAt == null) {
      return null;
    }
    return StoredSession(
      accessToken: token,
      expiresAt: expiresAt.toUtc(),
    );
  }

  @override
  Future<void> clear() async {
    await _storage.delete(key: _accessTokenKey);
    await _storage.delete(key: _expiresAtKey);
  }
}

/// Lightweight in-memory implementation for unit and widget tests.
class InMemoryTokenStorage implements TokenStorage {
  StoredSession? _session;

  @override
  Future<void> saveSession({
    required String accessToken,
    required DateTime expiresAt,
  }) async {
    _session = StoredSession(
      accessToken: accessToken,
      expiresAt: expiresAt.toUtc(),
    );
  }

  @override
  Future<StoredSession?> readSession() async => _session;

  @override
  Future<void> clear() async {
    _session = null;
  }
}
