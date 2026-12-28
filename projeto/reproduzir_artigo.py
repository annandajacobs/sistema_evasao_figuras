"""Executa em sequência os principais experimentos e figuras"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    cmd = [sys.executable, *args]
    print("$", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    run("main.py", "42")
    run("analises/analise_analitica.py", "--saida", "resultados_melhorias")
    run("analises/sensibilidade_pesos.py", "--saida", "resultados_melhorias")
    run("analises/avaliacao_melhorias.py", "--saida", "resultados_melhorias")
    run("analises/mapa_condicoes.py", "--saida", "resultados_melhorias")
    run("analises/sensibilidade_desempenho.py", "--saida", "resultados_melhorias")
    run("analises/erro_sensor_grade.py", "--saida", "resultados_melhorias")
    run("analises/figuras_melhorias.py", "--dados", "resultados_melhorias", "--saida", "figuras")
    print("\nReprodução concluída.")
    print(f"Resultados: {ROOT / 'resultados_melhorias'}")
    print(f"Figuras:    {ROOT / 'figuras'}")


if __name__ == "__main__":
    main()
