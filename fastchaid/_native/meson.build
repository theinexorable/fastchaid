# Compiled code (design record, section 9.3): one extension_module() per .pyx.
py.install_sources(
  ['__init__.py', '_entry.pyi'],
  subdir: 'fastchaid/_native',
)

# _distributions.h and the .pxd files are found next to the .pyx files.
native_inc = include_directories('.')

foreach name : ['_entry', '_grow', '_merge', '_predict', '_random', '_stats', '_tables']
  py.extension_module(
    name,
    name + '.pyx',
    cython_args: cython_args,
    include_directories: native_inc,
    install: true,
    subdir: 'fastchaid/_native',
  )
endforeach
