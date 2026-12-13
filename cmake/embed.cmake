# Embed a binary file as a C byte array: cmake -DIN=file -DOUT=file.c -P embed.cmake
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" len)
math(EXPR n "${len} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," arr "${hex}")
file(WRITE "${OUT}" "#include <stddef.h>\nconst unsigned char pt_device_ir[] = {${arr}};\nconst size_t pt_device_ir_size = ${n};\n")
