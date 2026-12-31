import 'package:flutter/foundation.dart';

import '../../domain/models/models.dart';
import '../network/api_error.dart';

/// Tracks the authenticated user and handles clean session expiry redirects.
///
/// Never stores or exposes raw tokens in memory; tokens live in `TokenStorage`.
class SessionController extends ChangeNotifier {
  User? _currentUser;
  String? _sessionNotice;

  User? get currentUser => _currentUser;
  bool get isAuthenticated => _currentUser != null;

  /// Safe one-time message shown on Login after `401 token_expired`.
  String? get sessionNotice => _sessionNotice;

  void setAuthenticated(User user) {
    _currentUser = user;
    _sessionNotice = null;
    notifyListeners();
  }

  void clearSession({String? notice}) {
    _currentUser = null;
    _sessionNotice = notice;
    notifyListeners();
  }

  void handleUnauthorized(ApiError error) {
    final message = error.isTokenExpired
        ? 'Your session has expired. Please sign in again.'
        : error.message;
    clearSession(notice: message);
  }

  void consumeSessionNotice() {
    _sessionNotice = null;
  }
}
