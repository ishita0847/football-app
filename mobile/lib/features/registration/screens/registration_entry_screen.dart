import 'package:flutter/material.dart';

import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';

/// Registration entry screen allowing staff to choose **Register Team** vs.
/// **Register Player** (Version 1: staff-only, no player self-registration).
class RegistrationEntryScreen extends StatelessWidget {
  const RegistrationEntryScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Scaffold(
      appBar: AppBar(title: const Text('Registration')),
      body: Column(
        children: [
          const MockModeBanner(),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Card(
                  child: ListTile(
                    contentPadding: const EdgeInsets.all(16),
                    leading: CircleAvatar(
                      backgroundColor: scheme.secondaryContainer,
                      child: Icon(
                        Icons.group_add_outlined,
                        color: scheme.onSecondaryContainer,
                      ),
                    ),
                    title: const Text(
                      'Register Team',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    subtitle: const Text(
                      'Create a U15 or U17 team (max 20 players) inside a tournament.',
                    ),
                    trailing: const Icon(Icons.chevron_right),
                    onTap: () => Navigator.of(context).pushNamed(
                      AppRoutes.tournamentsTeams,
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Card(
                  child: ListTile(
                    contentPadding: const EdgeInsets.all(16),
                    leading: CircleAvatar(
                      backgroundColor: scheme.primaryContainer,
                      child: Icon(
                        Icons.person_add_outlined,
                        color: scheme.onPrimaryContainer,
                      ),
                    ),
                    title: const Text(
                      'Register Player',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                    subtitle: const Text(
                      'Enter CRS ID and player details, then capture registration photo.',
                    ),
                    trailing: const Icon(Icons.chevron_right),
                    onTap: () => Navigator.of(context).pushNamed(
                      AppRoutes.playerForm,
                      arguments: const PlayerFormRouteArgs(),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
