"""Устойчивая внешняя сортировка TXT и CSV методом N-путевого слияния."""

import argparse
import csv
import heapq
import math
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from operator import itemgetter
from pathlib import Path
from typing import Callable, Sequence

BLOCK_RECORDS = 10_000
DEFAULT_WAYS = 8
CONVERTERS = {"i": int, "f": float, "s": str}
PathType = str | Path
Key = str | int | Callable | None


@dataclass
class _Records:
    """Чтение и сравнение записей для одного выходного файла."""

    key: Key
    type_data: str
    is_csv: bool = False
    header: list[str] | None = None
    column: int | None = None

    def check_header(self, header):
        """Проверяет заголовок CSV и находит столбец сортировки."""
        if not header:
            raise ValueError("Отсутствует заголовок CSV")
        if self.header is not None and header != self.header:
            raise ValueError("Заголовок CSV отличается от заголовка первого файла")
        self.header = header
        if isinstance(self.key, int):
            if not 1 <= self.key <= len(header):
                raise ValueError(f"Номер столбца {self.key} вне диапазона 1–{len(header)}")
            self.column = self.key - 1
        elif not callable(self.key):
            if not self.key:
                raise ValueError("Для CSV укажите имя или номер столбца")
            if self.key not in header:
                raise ValueError(f"Столбец {self.key!r} отсутствует в заголовке")
            self.column = header.index(self.key)

    def sort_key(self, row):
        """Вычисляет ключ без изменения исходных значений."""
        if callable(self.key):
            if self.is_csv:
                row = dict(zip(self.header, row))
            value = self.key(row)
        else:
            field = row
            if self.is_csv:
                field = row[self.column]
            try:
                value = CONVERTERS[self.type_data](field)
            except ValueError as error:
                raise ValueError(f"Не удалось преобразовать {field!r} в тип {self.type_data}") from error
        if isinstance(value, float) and math.isnan(value):
            raise ValueError("Ключ NaN недопустим")
        return value

    def read(self, stream, *, source=False):
        """Выдаёт пары (ключ, запись). Заголовок есть только в исходных CSV."""
        if self.is_csv:
            rows = csv.reader(stream, strict=True)
        else:
            rows = (line.rstrip("\r\n") for line in stream)
        number = 1
        try:
            if source and self.is_csv:
                self.check_header(next(rows, None))
                number += 1
            for row in rows:
                if self.is_csv and len(row) != len(self.header):
                    raise ValueError(f"Ожидалось полей {len(self.header)}, получено {len(row)}")
                yield self.sort_key(row), row
                number += 1
        except (csv.Error, ValueError, TypeError, LookupError) as error:
            raise ValueError(f"{stream.name}, запись {number}. {error}") from error

    def sources(self, paths):
        """Читает источники по очереди."""
        self.header = None
        for path in paths:
            with path.open(encoding="utf-8", newline="") as stream:
                yield from self.read(stream, source=True)

    def write_run(self, path, entries):
        """Записывает серию без ключей и заголовка."""
        with path.open("w", encoding="utf-8", newline="") as stream:
            if self.is_csv:
                csv.writer(stream).writerows(row for _, row in entries)
            else:
                stream.writelines(row + "\n" for _, row in entries)


def _make_runs(paths, directory, records, reverse):
    """Сортирует по одному блоку и возвращает число записанных серий."""
    entries = records.sources(paths)
    count = 0
    while block := list(islice(entries, BLOCK_RECORDS)):
        block.sort(key=itemgetter(0), reverse=reverse)
        records.write_run(directory / f"0-{count}.run", block)
        count += 1
        block.clear()
    return count


def _merge_group(group, target, records, reverse):
    """Сливает группу серий. При равных ключах сохраняет порядок серий."""
    if len(group) == 1:
        group[0].rename(target)
        return
    with ExitStack() as stack:
        readers = []
        for path in group:
            stream = stack.enter_context(path.open(encoding="utf-8", newline=""))
            readers.append(records.read(stream))
        # heapq.merge держит в куче по одной записи из каждой активной серии.
        merged = heapq.merge(*readers, key=itemgetter(0), reverse=reverse)
        records.write_run(target, merged)
    for path in group:
        path.unlink()


def _merge_runs(directory, count, records, reverse, ways):
    """Объединяет соседние серии группами до N штук, пока не останется одна."""
    if count == 0:
        return None
    phase = 0
    while count > 1:
        next_count = 0
        for start in range(0, count, ways):
            stop = min(start + ways, count)
            group = [directory / f"{phase}-{i}.run" for i in range(start, stop)]
            target = directory / f"{phase + 1}-{next_count}.run"
            _merge_group(group, target, records, reverse)
            next_count += 1
        phase += 1
        count = next_count
    return directory / f"{phase}-0.run"


def _sort_files(paths, destination, records, reverse, ways):
    """Готовит результат рядом с назначением и заменяет файл после закрытия."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        directory = Path(work)
        count = _make_runs(paths, directory, records, reverse)
        last_run = _merge_runs(directory, count, records, reverse, ways)
        result = directory / "result"
        with result.open("w", encoding="utf-8", newline="") as stream:
            if records.is_csv:
                csv.writer(stream).writerow(records.header)
            if last_run:
                with last_run.open(encoding="utf-8", newline="") as source:
                    shutil.copyfileobj(source, stream)
        os.replace(result, destination)


def _check_paths(paths, destination):
    """Проверяет все пути до первой замены файла."""
    if not paths:
        raise ValueError("Укажите хотя бы один исходный файл")
    if destination and destination.exists() and not destination.is_file():
        raise ValueError(f"{destination} — укажите файл для записи")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Исходный файл не найден или не является файлом — {path}")
        if destination and destination.exists() and destination.samefile(path):
            raise ValueError(f"Выходной файл {destination} совпадает с источником {path}")


def _csv_mode(is_csv, key, path):
    """Проверяет совместимость формата с ключом без обращения к расширению файла."""
    if isinstance(key, bool) or not (key is None or isinstance(key, (str, int)) or callable(key)):
        raise ValueError(f"{path} — недопустимый ключ сортировки {key!r}")
    column_given = isinstance(key, int) or (isinstance(key, str) and key != "")
    if is_csv is None:
        # Старые вызовы Python задают CSV только именем или номером столбца.
        return column_given
    if not isinstance(is_csv, bool):
        raise ValueError("is_csv должен быть логическим значением")
    if column_given and not is_csv:
        raise ValueError(f"{path} — выбор столбца доступен только для CSV")
    return is_csv


def external_n_way_merge_sort(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    src: PathType | Sequence[PathType],
    output: PathType | None = None,
    reverse: bool = False,
    key: Key = None,
    type_data: str = "s",
    ways: int = DEFAULT_WAYS,
    is_csv: bool | None = None,
) -> None:
    """Сортирует файлы на месте или объединяет их в файл output.

    is_csv=True задаёт CSV, is_csv=False — обычный текст. Если параметр
    пропущен, имя или номер столбца включает CSV для совместимости.
    Ключ CSV — имя столбца, номер с единицы или функция от словаря.
    Для TXT функция получает строку. Без функции тип сравнения задаёт
    type_data (i — целые числа, f — вещественные числа, s — строки).
    ways задаёт максимальное число серий в одной группе слияния.
    """
    if isinstance(ways, bool) or not isinstance(ways, int) or ways < 2:
        raise ValueError("ways должен быть целым числом от 2")
    if isinstance(src, (str, Path)):
        src = [src]
    paths = [Path(path) for path in src]
    destination = None
    if output is not None and output != "":
        destination = Path(output)
    _check_paths(paths, destination)
    if not isinstance(reverse, bool):
        raise ValueError("reverse должен быть логическим значением")
    if type_data not in CONVERTERS:
        raise ValueError("type_data должен быть i, f или s")
    is_csv = _csv_mode(is_csv, key, paths[0])
    records = _Records(key, type_data, is_csv)

    previous_limit = None
    if is_csv:
        previous_limit = csv.field_size_limit(sys.maxsize)
    try:
        if destination:
            _sort_files(paths, destination, records, reverse, ways)
        else:
            for path in paths:
                _sort_files([path], path, records, reverse, ways)
    finally:
        if previous_limit is not None:
            csv.field_size_limit(previous_limit)


external_natural_merge_sort = external_n_way_merge_sort  # Имя для импорта в исходных тестах.


def main() -> int:
    """Разбирает параметры CLI и возвращает код завершения."""
    parser = argparse.ArgumentParser(
        description="Внешняя сортировка TXT и CSV. Без -o утилита изменяет каждый входной файл на месте."
    )
    parser.add_argument("src", nargs="+", help="исходные файлы одного формата")
    parser.add_argument("--csv", action="store_true", help="читать CSV с заголовком (по умолчанию обычный текст)")
    parser.add_argument("-o", "--output", help="общий выходной файл")
    parser.add_argument("--reverse", action="store_true", help="сортировать по невозрастанию")
    columns = parser.add_mutually_exclusive_group()
    columns.add_argument("--key", help="имя столбца CSV")
    columns.add_argument("--column", dest="key", type=int, help="номер столбца CSV с единицы")
    parser.add_argument("--type", choices=CONVERTERS, default="s", help="i — целые, f — вещественные, s — строки")
    parser.add_argument("--ways", type=int, default=DEFAULT_WAYS,
                        help="число серий для слияния (от 2, по умолчанию %(default)s)")
    args = parser.parse_args()
    if args.csv and args.key in (None, ""):
        parser.error("Для CSV укажите --key или --column")
    if not args.csv and args.key is not None:
        parser.error("Для выбора столбца добавьте --csv")
    try:
        external_n_way_merge_sort(args.src, args.output, args.reverse, args.key, args.type, ways=args.ways, is_csv=args.csv)
    except (OSError, ValueError, csv.Error) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
