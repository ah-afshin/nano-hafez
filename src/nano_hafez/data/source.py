import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class GanjoorSource:
    """
    get poems as json files from Ganjoor data on github.
    """
    def __init__(self,
                poet: str = 'hafez',
                root: Path = Path.cwd(),
                local_dir: str = 'data/raw/ganjoor/hafez',
                repo_ref: str = 'main',
            ) -> None:
        self.poet_name = poet
        self.poet_dir = root / local_dir

        self.url = (
            "https://raw.githubusercontent.com/"
            f"ganjoor/ganjoor-data/{repo_ref}/"
            f"poets/{poet}"
        )

        self.file_hashes = {}

    def _load_json(self, path: Path) -> dict:
        file_path = self.poet_dir / path

        if not file_path.exists():
            # must download the files then (get them from the Ganjoor website)
            url = f"{self.url}/{path.as_posix()}"
            request = Request(url, headers={"User-Agent": "nano-hafez"})

            try:
                with urlopen(request, timeout=30) as response:
                    content = response.read()
            
            except (HTTPError, URLError, TimeoutError) as exc:
                raise RuntimeError(f"couldn't download {url}") from exc

            # save them for the next run
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(content)

        else:
            # just load the files
            content = file_path.read_bytes()
        
        name = path.as_posix()      # the name comes from a relative path
        self.file_hashes[name] = hashlib.sha256(content).hexdigest()
        
        return json.loads(content.decode("utf-8-sig"))

    def collect_poems(self,
                category_url: str,
                collect_child_categories: bool = True,
            ) -> list[tuple[str, str, dict]]:
        results = []
        visited_categories = set()
        visited_poems = set()

        def visit_category(category_url: str):
            if category_url in visited_categories:
                return

            visited_categories.add(category_url)
            category_path = Path(*PurePosixPath(category_url.lstrip("/")).parts[1:])
            category = self._load_json(category_path / "_cat.json")
            category_title = category.get("Title", category_url)

            for poem_ref in category.get("Poems", []):
                poem_url = poem_ref.get("FullUrl")

                if not poem_url:
                    raise ValueError(f"poem reference has no FullUrl: {poem_ref}")
                poem_path = Path(*PurePosixPath(poem_url.lstrip("/")).parts[1:]).with_suffix('.json')
                poem = self._load_json(poem_path)

                poem_id = poem.get("Id")
                if poem_id is None:
                    raise ValueError(f"missing poem id: {poem_url}")
                if poem_id in visited_poems:
                    continue
                visited_poems.add(poem_id)

                results.append((category_url,category_title, poem))

                if collect_child_categories:
                    for child in category.get("ChildCats", []):
                        child_url = child.get("FullUrl")
                        if child_url:
                            visit_category(child_url)

        visit_category(category_url)
        return results
