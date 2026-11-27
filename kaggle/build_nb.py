import json, sys, os
src = open(sys.argv[1], encoding='utf-8').read()
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": src.splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
out = os.path.splitext(sys.argv[1])[0] + '.ipynb'
json.dump(nb, open(out, 'w', encoding='utf-8'), indent=1)
print(out)
