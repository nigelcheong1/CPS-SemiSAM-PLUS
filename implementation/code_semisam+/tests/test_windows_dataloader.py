import ast
import os
import unittest


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class WindowsDataLoaderTests(unittest.TestCase):
    def test_worker_init_functions_are_picklable_top_level_functions(self):
        script_names = [
            "CPS_SemiSAM_train_MT_3D.py",
        ]

        for script_name in script_names:
            with self.subTest(script=script_name):
                path = os.path.join(ROOT, script_name)
                with open(path, "r", encoding="utf-8") as handle:
                    tree = ast.parse(handle.read(), filename=path)

                nested_worker_functions = []
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for child in ast.iter_child_nodes(node):
                            if (
                                isinstance(child, ast.FunctionDef)
                                and child.name == "worker_init_fn"
                            ):
                                nested_worker_functions.append(child.name)

                top_level_names = [
                    node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                ]

                self.assertEqual(nested_worker_functions, [])
                self.assertIn("worker_init_fn", top_level_names)


if __name__ == "__main__":
    unittest.main()
