# Compiled code (design record, section 9.3): one extension_module() per .pyx.
py.install_sources(
  ['__init__.py', '_entry.pyi'],
  subdir: 'fastchaid/_native',
)

py.extension_module(
  '_entry',
  '_entry.pyx',
  cython_args: cython_args,
  install: true,
  subdir: 'fastchaid/_native',
)
