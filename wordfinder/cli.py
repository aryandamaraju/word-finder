"""Command line interface: python -m wordfinder "the fear of heights" --sentence "..." """
from __future__ import annotations

import argparse

from .factory import build_finder


def print_result(result):
    c = result.constraints
    print(f"constraints: pos={c.pos} form={c.form} first_letters={c.first_letters}")
    if not result.ranked:
        print("no candidates passed the rules")
    for i, cand in enumerate(result.ranked[:5], 1):
        print(f"{i}. {cand.surface or cand.word}  (score {cand.score:.2f})  {cand.explanation}")
        if cand.filled_sentence:
            print(f"     {cand.filled_sentence}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wordfinder")
    ap.add_argument("description")
    ap.add_argument("--sentence", help="sentence with ___ marking the blank")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-datamuse", action="store_true")
    args = ap.parse_args(argv)

    finder = build_finder(use_llm=not args.no_llm, use_datamuse=not args.no_datamuse)
    result = finder.find(args.description, args.sentence)
    print_result(result)
    if result.question:
        labels = list(result.question.options)
        print("\n" + result.question.text)
        for i, label in enumerate(labels, 1):
            print(f"  {i}) {label}")
        choice = input("Pick a number (or press Enter to skip): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(labels):
            print_result(finder.answer(result, labels[int(choice) - 1]))


if __name__ == "__main__":
    main()
