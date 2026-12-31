import '../enums/app_enums.dart';

class User {
  const User({
    required this.id,
    required this.name,
    required this.role,
    this.email,
    this.status = 'active',
    this.createdAt,
  });

  final String id;
  final String name;
  final UserRole role;

  /// Returned by `POST /users` and `GET /users`; may be omitted by `GET /auth/me`.
  final String? email;

  final String status;
  final DateTime? createdAt;

  factory User.fromJson(Map<String, dynamic> json) {
    final rawCreatedAt = json['created_at'];
    return User(
      id: json['id'] as String,
      name: json['name'] as String,
      role: UserRole.fromJson(json['role'] as String?),
      email: json['email'] as String?,
      status: json['status'] as String? ?? 'active',
      createdAt: rawCreatedAt is String && rawCreatedAt.isNotEmpty
          ? DateTime.tryParse(rawCreatedAt)?.toUtc()
          : null,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'role': role.apiValue,
        if (email != null) 'email': email,
        'status': status,
        if (createdAt != null)
          'created_at': createdAt!.toUtc().toIso8601String(),
      };
}

class LoginResponse {
  const LoginResponse({
    required this.accessToken,
    required this.expiresAt,
    required this.user,
    this.tokenType = 'bearer',
  });

  final String accessToken;
  final String tokenType;
  final DateTime expiresAt;
  final User user;

  factory LoginResponse.fromJson(Map<String, dynamic> json) {
    return LoginResponse(
      accessToken: json['access_token'] as String,
      tokenType: json['token_type'] as String? ?? 'bearer',
      expiresAt: DateTime.parse(json['expires_at'] as String).toUtc(),
      user: User.fromJson(Map<String, dynamic>.from(json['user'] as Map)),
    );
  }
}

class CreateUserRequest {
  const CreateUserRequest({
    required this.name,
    required this.email,
    required this.password,
    required this.role,
  });

  final String name;
  final String email;
  final String password;
  final UserRole role;

  Map<String, dynamic> toJson() => {
        'name': name,
        'email': email,
        'password': password,
        'role': role.apiValue,
      };
}
