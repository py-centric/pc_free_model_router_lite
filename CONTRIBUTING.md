# Contributing

Thank you for contributing to this PyCentric open-source project.

## Constitutional Quality Gates

Before opening a pull request, ensure all checks pass locally:

1. **Zero Em-Dashes (`[INV-TYPOGRAPHY]`)**: Never use Unicode em-dashes or en-dashes in code, comments, or documentation. Use ASCII hyphens (`-`), colons (`:`), and parentheses.
2. **Integer Minor Cents (`[INV-ZAR-CENTS]`)**: Never use floating-point numbers for currency calculations.
3. **Tests & Linting**: Run `task test` and `task lint` (or the repository CI workflow) with zero warnings or failures.
4. **OSI License Purity (`[INV-LICENSE-OSI]`)**: Do not introduce proprietary `pc_*` dependencies or incompatible copyleft/non-commercial assets.
5. **Conventional Commits**: Format commit messages as `type(scope): summary`.
