import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../domain/models/models.dart';

/// Registration player details form (CRS ID, full name, optional jersey number).
class PlayerFormScreen extends StatefulWidget {
  const PlayerFormScreen({super.key, this.team});

  final Team? team;

  @override
  State<PlayerFormScreen> createState() => _PlayerFormScreenState();
}

class _PlayerFormScreenState extends State<PlayerFormScreen> {
  final _formKey = GlobalKey<FormState>();
  final _crsIdController = TextEditingController();
  final _nameController = TextEditingController();
  final _jerseyController = TextEditingController();

  bool _submitting = false;
  String? _idempotencyKey;

  @override
  void dispose() {
    _crsIdController.dispose();
    _nameController.dispose();
    _jerseyController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate() || _submitting) return;
    final deps = AppScope.of(context);
    _idempotencyKey ??= deps.idempotencyKeys.nextKey();

    final team = widget.team;
    if (team == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Select a team from Tournaments & Teams first.'),
        ),
      );
      return;
    }

    setState(() => _submitting = true);
    try {
      final player = await deps.playerService.createPlayer(
        CreatePlayerRequest(
          teamId: team.id,
          crsId: _crsIdController.text.trim(),
          fullName: _nameController.text.trim(),
          jerseyNumber: int.tryParse(_jerseyController.text.trim()),
        ),
        idempotencyKey: _idempotencyKey,
      );
      if (mounted) {
        Navigator.of(context).pushReplacementNamed(
          AppRoutes.registrationCamera,
          arguments: RegistrationCameraRouteArgs(player: player, team: team),
        );
      }
    } finally {
      if (mounted) {
        setState(() => _submitting = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Register Player')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(16),
              child: Form(
                key: _formKey,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    if (widget.team != null)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 12),
                        child: Text(
                          'Team: ${widget.team!.name} (${widget.team!.ageGroup.apiValue})',
                          style: Theme.of(context).textTheme.titleSmall,
                        ),
                      ),
                    TextFormField(
                      controller: _crsIdController,
                      decoration: const InputDecoration(
                        labelText: 'CRS ID (required, unique)',
                        hintText: 'PL0000506233',
                      ),
                      validator: (v) =>
                          (v == null || v.trim().isEmpty) ? 'Required' : null,
                    ),
                    const SizedBox(height: 12),
                    TextFormField(
                      controller: _nameController,
                      decoration: const InputDecoration(labelText: 'Full name'),
                      validator: (v) =>
                          (v == null || v.trim().isEmpty) ? 'Required' : null,
                    ),
                    const SizedBox(height: 12),
                    TextFormField(
                      controller: _jerseyController,
                      keyboardType: TextInputType.number,
                      decoration: const InputDecoration(
                        labelText: 'Jersey number (optional)',
                      ),
                    ),
                    const SizedBox(height: 20),
                    FilledButton.icon(
                      onPressed: _submitting ? null : _submit,
                      icon: const Icon(Icons.camera_alt_outlined),
                      label: const Text('Save & Open Registration Camera'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
