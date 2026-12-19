"""Проверки внешней сортировки, слияния серий и командной строки."""

import csv
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import external_sort
from external_sort import _merge_group, external_n_way_merge_sort as sort


def write_csv(path, rows):
    """Создаёт CSV с заданными полями, включая многострочные значения."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def read_csv(path):
    """Читает результат для сравнения всех полей небольшого тестового файла."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


class FileTestCase(unittest.TestCase):
    """Каждый тест работает в отдельном каталоге."""

    def setUp(self):
        """Готовит пути к источникам и результату."""
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        self.first = self.directory / "first.txt"
        self.second = self.directory / "second.txt"
        self.output = self.directory / "result.txt"


class SortTests(FileTestCase):
    """Проверки функции сортировки и слияния серий."""

    def test_signature(self):
        """Проверяет доступные имена и параметр слияния."""
        self.assertFalse(hasattr(external_sort, "my_sort"))
        self.assertIs(sort, external_sort.external_natural_merge_sort)
        parameters = inspect.signature(sort).parameters
        self.assertEqual(list(parameters), ["src", "output", "reverse", "key", "type_data", "ways", "is_csv"])
        self.assertEqual(parameters["ways"].default, 8)
        self.assertEqual(parameters["ways"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)

    @patch.multiple(external_sort, BLOCK_RECORDS=2)
    def test_two_passes(self):
        """Воспроизводит четыре серии и два прохода при N = 3."""
        self.first.write_text("8\n3\n7\n1\n6\n2\n5\n4", encoding="utf-8")
        groups = []

        def observe(group, target, records, reverse):
            """Запоминает содержимое малых серий перед каждым слиянием."""
            groups.append([path.read_text(encoding="utf-8").splitlines() for path in group])
            _merge_group(group, target, records, reverse)

        with patch.object(external_sort, "_merge_group", observe):
            sort(self.first, None, False, None, "i", 3)
        self.assertEqual(groups, [
            [["3", "8"], ["1", "7"], ["2", "6"]],
            [["4", "5"]],
            [["1", "2", "3", "6", "7", "8"], ["4", "5"]],
        ])
        self.assertEqual(self.first.read_text(encoding="utf-8"), "1\n2\n3\n4\n5\n6\n7\n8\n")

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_txt_content(self):
        """Проверяет пустой файл, пробелы, дубликаты и разные окончания строк."""
        self.first.touch()
        sort(str(self.first))
        self.assertEqual(self.first.read_bytes(), b"")
        self.first.write_bytes(" я \r\n\r\nб\rб\n \n".encode())
        sort(self.first, key="", ways=2)
        self.assertEqual(self.first.read_bytes(), "\n \n я \nб\nб\n".encode())

    @patch.multiple(external_sort, BLOCK_RECORDS=2)
    def test_stability(self):
        """Проверяет устойчивость по числу и по строке при разных размерах группы."""
        left = ["02", "1", "10", "2", "01"]
        right = ["002", "001", "010", "2", "1"]
        self.first.write_text("\n".join(left), encoding="utf-8")
        self.second.write_text("\n".join(right), encoding="utf-8")
        paths = [self.first, self.second]
        originals = [path.read_bytes() for path in paths]
        for group_size in (2, 20):
            for reverse in (False, True):
                for key in (None, lambda line: line.lstrip("0")):
                    with self.subTest(group_size=group_size, reverse=reverse, key=key):
                        sort(paths, self.output, reverse, key, "i", ways=group_size)
                        expected = sorted(left + right, key=key or int, reverse=reverse)
                        self.assertEqual(self.output.read_text(encoding="utf-8").splitlines(), expected)
                        self.assertEqual([path.read_bytes() for path in paths], originals)

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_csv_fields(self):
        """Сравнивает записи CSV после объединения по имени, номеру и функции."""
        paths = [self.directory / "a.csv", self.directory / "b.csv"]
        header = ["название", "цена"]
        rows = [['А, "Б"', "002"], ["строка\nдва", "10"], ["я\r\nю", "2.0"], ["", "-1"]]
        write_csv(paths[0], [header, *rows[:2]])
        write_csv(paths[1], [header, *rows[2:]])
        originals = [path.read_bytes() for path in paths]
        for key in ("цена", 2, lambda row: float(row["цена"])):
            for reverse in (False, True):
                with self.subTest(key=key, reverse=reverse):
                    sort(paths, self.output, reverse, key, "f", ways=2, is_csv=True)
                    expected = sorted(rows, key=lambda row: float(row[1]), reverse=reverse)
                    self.assertEqual(read_csv(self.output), [header, *expected])
                    self.assertEqual([path.read_bytes() for path in paths], originals)

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_long_csv_field(self):
        """Сортирует длинное поле и восстанавливает настройку модуля csv."""
        source = self.directory / "long.csv"
        limit = csv.field_size_limit()
        text = "ю" * 150_000
        write_csv(source, [["id", "data"], ["2", text], ["1", "x"]])
        sort(source, key="id")
        self.assertEqual(csv.field_size_limit(), limit)
        self.assertEqual(source.read_bytes(), f"id,data\r\n1,x\r\n2,{text}\r\n".encode())

    def test_csv_in_place(self):
        """Допускает разные заголовки при раздельной сортировке и CSV в TXT."""
        write_csv(self.first, [["код", "дата"]])
        write_csv(self.second, [["sort"], ["б"], ["а"]])
        sort([self.first, self.second], "", key=1)
        self.assertEqual(read_csv(self.first), [["код", "дата"]])
        self.assertEqual(read_csv(self.second), [["sort"], ["а"], ["б"]])
        sort(self.second, key="sort", reverse=True)
        self.assertEqual(read_csv(self.second), [["sort"], ["б"], ["а"]])

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_csv_validation(self):
        """Проверяет путь и номер логической записи при ошибке в CSV."""
        source = self.directory / "input.csv"
        for key, rows, number in [
            ("id", [], 1),
            (None, [["id"]], 1),
            ("", [["id"]], 1),
            ("name", [["id"]], 1),
            (0, [["id"]], 1),
            (2, [["id"]], 1),
            ("id", [["id", "name"], ["0", "a\nb"], ["1"]], 3),
            ("id", [["id"], ["1", "2"]], 2),
            ("id", [["id"], ["NaN"]], 2),
        ]:
            with self.subTest(key=key, rows=rows):
                write_csv(source, rows)
                original = source.read_bytes()
                with self.assertRaisesRegex(ValueError, f"input.csv, запись {number}"):
                    sort(source, key=key, type_data="f", is_csv=True)
                self.assertEqual(source.read_bytes(), original)

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_header_order(self):
        """Отклоняет перестановку столбцов при объединении источников."""
        write_csv(self.first, [["a", "b"], ["2", "3"]])
        write_csv(self.second, [["b", "a"]])
        with self.assertRaisesRegex(ValueError, "second.txt, запись 1"):
            sort([self.first, self.second], self.output, key="a")
        self.assertFalse(self.output.exists())

    @patch.multiple(external_sort, BLOCK_RECORDS=2)
    def test_last_block_error(self):
        """После сбоя сохраняет старый результат и удаляет временные файлы."""
        self.first.write_bytes(b"3\n1\n2\n4\nbad")
        self.output.write_bytes(b"keep")
        before = set(self.directory.iterdir())
        for output in (self.output, None):
            with self.assertRaisesRegex(ValueError, "first.txt, запись 5.*bad"):
                sort(self.first, output, type_data="i")
            self.assertEqual(self.output.read_bytes(), b"keep")
            self.assertEqual(self.first.read_bytes(), b"3\n1\n2\n4\nbad")
            self.assertEqual(set(self.directory.iterdir()), before)

    @patch.multiple(external_sort, BLOCK_RECORDS=1)
    def test_replace_error(self):
        """При отказе замены удаляет готовый временный файл и сохраняет старый."""
        self.first.write_bytes(b"2\n1")
        self.output.write_bytes(b"old")
        before = set(self.directory.iterdir())
        with patch.object(os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            sort(self.first, self.output)
        self.assertEqual(self.output.read_bytes(), b"old")
        self.assertEqual(set(self.directory.iterdir()), before)

    def test_independent_replacements(self):
        """Проверяет предварительную проверку путей и независимую замену файлов."""
        self.first.write_bytes(b"2\n1\n")
        with self.assertRaises(FileNotFoundError):
            sort([self.first, self.second])
        self.assertEqual(self.first.read_bytes(), b"2\n1\n")
        self.second.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            sort([self.first, self.second], type_data="i")
        self.assertEqual(self.first.read_bytes(), b"1\n2\n")
        self.assertEqual(self.second.read_bytes(), b"bad")

    def test_output_aliases(self):
        """Запрещает перезапись источника через прямой путь и ссылки."""
        self.first.write_bytes(b"2\n1")
        self.second.symlink_to(self.first)
        os.link(self.first, self.output)
        for path in (self.first, self.second, self.output):
            with self.assertRaises(ValueError):
                sort(self.first, path)
            self.assertEqual(path.read_bytes(), b"2\n1")

    def test_parameters(self):
        """Проверяет недопустимые форматы, ключи и типы данных."""
        self.first.touch()
        with self.assertRaises(ValueError):
            sort([], self.output)
        with self.assertRaises(ValueError):
            sort(self.first, is_csv="false")
        with self.assertRaises(ValueError):
            sort(self.first, key="id", is_csv=False)
        for options in ({"reverse": 1}, {"type_data": "x"}, {"key": False}, {"key": 0.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                sort(self.first, **options)

    def test_invalid_ways(self):
        """Отклоняет неверный размер группы до изменения файла."""
        self.first.write_bytes(b"2\n1\n")
        for value in (0, 1, -2, True, 2.5, "3", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ways"):
                sort(self.first, ways=value)
            self.assertEqual(self.first.read_bytes(), b"2\n1\n")

    def test_large_file(self):
        """Проверяет 100 003 записи, потоковое чтение и число открытых серий."""
        size = 100_003
        with self.first.open("w", encoding="utf-8") as stream:
            for number in range(size, 0, -1):
                stream.write(f"{number}\n")

        original_open = Path.open
        active = []
        peak = 0

        @contextmanager
        def observe(path, mode="r", **kwargs):
            """Запрещает неограниченное чтение файла и считает открытые серии."""
            nonlocal peak
            with original_open(path, mode, **kwargs) as stream:
                if mode == "r":
                    read = stream.read

                    def bounded_read(length=-1):
                        """Разрешает копировать данные только частями."""
                        self.assertGreater(length, 0)
                        return read(length)

                    stream.read = bounded_read
                    stream.readlines = self.fail
                    if path.suffix == ".run":
                        active[:] = [item for item in active if not item.closed]
                        active.append(stream)
                        peak = max(peak, len(active))
                yield stream

        with patch.object(Path, "open", observe):
            sort(self.first, self.output, type_data="i", ways=3)
        self.assertEqual(peak, 3)
        self.assertTrue(all(item.closed for item in active))
        with self.output.open(encoding="utf-8") as stream:
            for number in range(1, size + 1):
                self.assertEqual(stream.readline(), f"{number}\n")
            self.assertEqual(stream.readline(), "")


class CliTests(FileTestCase):
    """Проверки параметров командной строки и выбора формата."""

    def cli(self, *arguments):
        """Запускает утилиту из каталога с входными файлами."""
        return subprocess.run(
            [sys.executable, "-B", external_sort.__file__, *arguments],
            cwd=self.directory, capture_output=True, text=True, check=False,
        )

    def test_cli(self):
        """Проверяет относительные пути, объединение и выбор столбца CSV."""
        self.first.write_bytes(b"2\n1")
        self.second.write_bytes(b"10")
        result = self.cli("first.txt", "second.txt", "-o", "result.txt", "--ways", "3", "--type", "i", "--reverse")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output.read_bytes(), b"10\n2\n1\n")
        source = self.directory / "prices.csv"
        write_csv(source, [["a", "b"], ["z", "2"], ["a", "1"]])
        result = self.cli("prices.csv", "--csv", "--column", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read_csv(source), [["a", "b"], ["a", "1"], ["z", "2"]])
        self.assertIn("на месте", " ".join(self.cli("--help").stdout.split()))

    def test_cli_plain_text(self):
        """Без флага даже файл .csv сортируется целиком, включая первую строку."""
        source = self.directory / "text.csv"
        source.write_bytes(b"z,a\nb,d\na,z\n")
        result = self.cli("text.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(source.read_bytes(), b"a,z\nb,d\nz,a\n")

    def test_cli_csv_without_extension(self):
        """Флаг --csv задаёт формат сразу для файлов с разными именами."""
        second = self.directory / "prices"
        header = ["name", "price"]
        write_csv(self.first, [header, ["a,b", "10"]])
        write_csv(second, [header, ["a\nb", "2"]])
        result = self.cli("--csv", "first.txt", "prices", "--key", "price", "--type", "i", "-o", "result.txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read_csv(self.output), [header, ["a\nb", "2"], ["a,b", "10"]])

    def test_cli_format_errors(self):
        """Отклоняет несовместимые флаги до изменения источника."""
        self.first.write_bytes(b"id\n2\n1\n")
        for arguments, hint in ((("--csv",), "--key"), (("--key", "id"), "--csv"), (("--column", "1"), "--csv")):
            with self.subTest(arguments=arguments):
                result = self.cli("first.txt", *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(hint, result.stderr.splitlines()[-1])
                self.assertEqual(self.first.read_bytes(), b"id\n2\n1\n")

    def test_cli_error(self):
        """Проверяет ненулевой код и сообщение в stderr при неверных аргументах."""
        self.first.write_bytes(b"1\nbad")
        for arguments in (
            ("--csv", "--key", "x", "--column", "1"), ("--ways", "1"), ("--ways", "2.5"), ("--type", "x"), ("--type", "i")
        ):
            result = self.cli("first.txt", *arguments)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(self.first.read_bytes(), b"1\nbad")


if __name__ == "__main__":
    unittest.main()
