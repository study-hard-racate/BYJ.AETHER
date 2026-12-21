"""Patch legacy ONNX Upsample modes for the OpenCV 4.10 DNN importer.

Usage: python scripts/patch_selfie_upsample.py source.onnx destination.onnx

Only the string attribute ``mode="linear"`` becomes ``mode="bilinear"`` on
Upsample/Resize nodes. Tensor weights and graph topology are untouched. The
script uses only the Python standard library so the shipped model can be
reproduced without installing onnx or protobuf.
"""

import pathlib
import sys


def read_varint(data, pos):
    value = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, pos
        shift += 7


def enc_varint(value):
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def parse_message(data):
    fields = []
    pos = 0
    while pos < len(data):
        key, pos = read_varint(data, pos)
        number, wire = key >> 3, key & 7
        start = pos
        if wire == 0:
            value, pos = read_varint(data, pos)
        elif wire == 1:
            pos += 8
            value = data[start:pos]
        elif wire == 2:
            size, pos = read_varint(data, pos)
            value = data[pos:pos + size]
            pos += size
        elif wire == 5:
            pos += 4
            value = data[start:pos]
        else:
            raise ValueError(f"unsupported wire type {wire}")
        fields.append((number, wire, value))
    return fields


def encode_message(fields):
    out = bytearray()
    for number, wire, value in fields:
        out += enc_varint((number << 3) | wire)
        if wire == 0:
            out += enc_varint(value)
        elif wire == 2:
            out += enc_varint(len(value))
            out += value
        else:
            out += value
    return bytes(out)


def patch_attribute(data):
    fields = parse_message(data)
    name = next((v for n, w, v in fields if n == 1 and w == 2), b"")
    changed = False
    if name == b"mode":
        patched = []
        for n, w, v in fields:
            if n == 4 and w == 2 and v == b"linear":
                v = b"bilinear"
                changed = True
            patched.append((n, w, v))
        fields = patched
    return encode_message(fields), changed


def patch_node(data):
    fields = parse_message(data)
    op_type = next((v for n, w, v in fields if n == 4 and w == 2), b"")
    changed = False
    patched = []
    for n, w, v in fields:
        if n == 5 and w == 2 and op_type in (b"Upsample", b"Resize"):
            v, attr_changed = patch_attribute(v)
            changed = changed or attr_changed
        patched.append((n, w, v))
    return encode_message(patched), changed


def patch_model(data):
    fields = parse_message(data)
    patched_model = []
    total = 0
    for n, w, v in fields:
        if n == 7 and w == 2:
            graph_fields = parse_message(v)
            patched_graph = []
            for gn, gw, gv in graph_fields:
                if gn == 1 and gw == 2:
                    gv, changed = patch_node(gv)
                    total += int(changed)
                patched_graph.append((gn, gw, gv))
            v = encode_message(patched_graph)
        patched_model.append((n, w, v))
    return encode_message(patched_model), total


src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
patched, count = patch_model(src.read_bytes())
dst.write_bytes(patched)
print(f"patched {count} Upsample/Resize attributes; {len(src.read_bytes())} -> {len(patched)} bytes")
