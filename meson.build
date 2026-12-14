# Top-level build description (design record, section 9.6).
# The version lives only in pyproject.toml (section 13.2).
project(
  'fastchaid',
  'c', 'cython',
  meson_version: '>= 1.5.0',
  default_options: ['buildtype=release', 'b_ndebug=if-release'],
)

py = import('python').find_installation(pure: false)

# Cython settings shared by every compiled module. The compiled code keeps no
# shared mutable state, so it is declared safe for free-threaded Python
# (design record, section 7, limit 10).
cython_args = [
  '-X', 'language_level=3',
  '-X', 'freethreading_compatible=True',
]

subdir('src/fastchaid')
