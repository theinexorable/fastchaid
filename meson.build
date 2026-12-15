# Top-level build description (design record, section 9.6).
# The version lives only in pyproject.toml (section 13.2).
project(
  'fastchaid',
  'c', 'cython',
  meson_version: '>= 1.5.0',
  default_options: ['buildtype=release', 'b_ndebug=if-release'],
)

py = import('python').find_installation(pure: false)

# Floating-point results must not depend on the compiler or CPU: forbid fusing
# a * b + c into one instruction (GCC fuses by default on CPUs that can, e.g.
# ARM64), which would change the rounding of the double-double arithmetic in
# _distributions.h. MSVC does not fuse under its default /fp:precise.
cc = meson.get_compiler('c')
add_project_arguments(cc.get_supported_arguments('-ffp-contract=off'), language: 'c')

# Cython settings shared by every compiled module. The compiled code keeps no
# shared mutable state, so it is declared safe for free-threaded Python
# (design record, section 7, limit 10).
cython_args = [
  '-X', 'language_level=3',
  '-X', 'freethreading_compatible=True',
]

subdir('src/fastchaid')
