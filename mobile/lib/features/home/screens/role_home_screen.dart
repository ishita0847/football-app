import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../domain/enums/app_enums.dart';

class RoleHomeScreen extends StatelessWidget {
  const RoleHomeScreen({super.key});

  Future<void> _logout(BuildContext context) async {
    final deps = AppScope.of(context);
    try {
      await deps.authService.logout();
    } catch (_) {
      // Clear local session even if server logout fails offline.
      await deps.tokenStorage.clear();
    }
    deps.session.clearSession();
    if (context.mounted) {
      Navigator.of(context).pushNamedAndRemoveUntil(
        AppRoutes.login,
        (route) => false,
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final deps = AppScope.of(context);
    final user = deps.session.currentUser;
    final role = user?.role ?? UserRole.referee;
    final theme = Theme.of(context);

    final tiles = <_HomeTileData>[
      _HomeTileData(
        icon: Icons.groups_outlined,
        title: 'Tournaments & Teams',
        subtitle: 'View U15/U17 teams, photo progress, and rosters',
        route: AppRoutes.tournamentsTeams,
      ),
      if (role == UserRole.admin)
        const _HomeTileData(
          icon: Icons.manage_accounts_outlined,
          title: 'Users & Staff',
          subtitle: 'View staff accounts and create registrar or referee logins',
          route: AppRoutes.staffManagement,
        ),
      if (role == UserRole.admin || role == UserRole.registrar)
        _HomeTileData(
          icon: Icons.person_add_outlined,
          title: 'Registration',
          subtitle: 'Register a team or a player',
          route: AppRoutes.registrationEntry,
        ),
      if (role == UserRole.referee || role == UserRole.admin)
        _HomeTileData(
          icon: Icons.camera_alt_outlined,
          title: 'Group Photo Verification',
          subtitle: 'Pick a team and capture match-day group photos',
          route: AppRoutes.groupCapture,
        ),
      if (role == UserRole.referee || role == UserRole.admin)
        _HomeTileData(
          icon: Icons.history,
          title: 'Verification History',
          subtitle: 'Inspect past runs and finalized attendance',
          route: AppRoutes.history,
        ),
      _HomeTileData(
        icon: Icons.photo_camera_back_outlined,
        title: 'Camera Trial (Stage 1)',
        subtitle: 'Verify full-resolution upright JPEG capture',
        route: AppRoutes.cameraTrial,
      ),
    ];

    return Scaffold(
      appBar: AppBar(
        title: Text('${role.label} Home'),
        actions: [
          IconButton(
            tooltip: 'Sign out',
            onPressed: () => _logout(context),
            icon: const Icon(Icons.logout),
          ),
        ],
      ),
      body: Column(
        children: [
          const MockModeBanner(),
          Expanded(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Card(
                  child: ListTile(
                    leading: CircleAvatar(
                      backgroundColor: theme.colorScheme.primaryContainer,
                      child: Icon(
                        Icons.badge_outlined,
                        color: theme.colorScheme.onPrimaryContainer,
                      ),
                    ),
                    title: Text(user?.name ?? 'Signed-in Staff'),
                    subtitle: Text(
                      '${role.label} · ${deps.useLocalMocks ? 'Local mocks' : deps.config.apiBaseUrl}',
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                for (final tile in tiles) ...[
                  Card(
                    child: ListTile(
                      leading: Icon(tile.icon, color: theme.colorScheme.primary),
                      title: Text(
                        tile.title,
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                      subtitle: Text(tile.subtitle),
                      trailing: const Icon(Icons.chevron_right),
                      onTap: () => Navigator.of(context).pushNamed(tile.route),
                    ),
                  ),
                  const SizedBox(height: 10),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _HomeTileData {
  const _HomeTileData({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.route,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final String route;
}
