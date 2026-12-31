import 'package:flutter/material.dart';

import 'core/di/app_dependencies.dart';
import 'core/routing/app_router.dart';
import 'core/routing/app_routes.dart';
import 'core/theme/app_theme.dart';

/// Root widget for the Player Face Verification App.
///
/// Wires [AppDependencies], [AppTheme], named routes via [AppRouter], and
/// automatic redirection to [AppRoutes.login] on `401 token_expired`.
class PlayerVerificationApp extends StatefulWidget {
  const PlayerVerificationApp({
    super.key,
    required this.dependencies,
  });

  final AppDependencies dependencies;

  @override
  State<PlayerVerificationApp> createState() => _PlayerVerificationAppState();
}

class _PlayerVerificationAppState extends State<PlayerVerificationApp> {
  @override
  void initState() {
    super.initState();
    widget.dependencies.onRedirectToLogin = _redirectToLogin;
  }

  void _redirectToLogin() {
    final nav = widget.dependencies.navigatorKey.currentState;
    if (nav != null) {
      nav.pushNamedAndRemoveUntil(AppRoutes.login, (route) => false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AppScope(
      dependencies: widget.dependencies,
      child: MaterialApp(
        title: 'Player Verification',
        debugShowCheckedModeBanner: false,
        navigatorKey: widget.dependencies.navigatorKey,
        theme: AppTheme.light(),
        darkTheme: AppTheme.dark(),
        initialRoute: AppRoutes.login,
        onGenerateRoute: AppRouter.onGenerateRoute,
      ),
    );
  }
}
