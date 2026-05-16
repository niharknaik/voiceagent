import regex
import sys
import os

print(f"Python version: {sys.version}")
print(f"Regex file: {regex.__file__}")
print(f"Regex contents: {dir(regex)}")

try:
    print(f"Regex.escape: {regex.escape}")
except AttributeError:
    print("Regex.escape is MISSING")

print(f"Sys Path: {sys.path}")
