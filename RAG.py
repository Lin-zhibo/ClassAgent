"""RAG module for poetry QA retrieval using LangChain + Chroma."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from agent import get_project_root, load_api_key


QUESTIONS_DATASET = "questions"
POEMS_DATASET = "poems"


def load_embedding_config(config_path: Path | None = None) -> dict[str, str]:
    """Load embedding model config from config/models.json."""
    if config_path is None:
        config_path = get_project_root() / "config" / "models.json"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing model config file: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        config_data = json.load(config_file)

    embedding_model_name = str(config_data.get("EMBEDDING_MODEL_NAME", "")).strip()
    embedding_model_url = str(config_data.get("EMBEDDING_MODEL_URL", "")).strip()

    if not embedding_model_name:
        raise ValueError("Config EMBEDDING_MODEL_NAME cannot be empty.")
    if not embedding_model_url:
        raise ValueError("Config EMBEDDING_MODEL_URL cannot be empty.")

    return {
        "EMBEDDING_MODEL_NAME": embedding_model_name,
        "EMBEDDING_MODEL_URL": embedding_model_url,
    }


def _build_embedding_client(model_name: str, base_url: str, api_key: str) -> OpenAIEmbeddings:
    """Create OpenAIEmbeddings with compatibility for argument names."""
    try:
        return OpenAIEmbeddings(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base=base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
        )
    except TypeError:
        return OpenAIEmbeddings(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
        )


class PoetryRAG:
    """Vector index for poetry QA data."""

    def __init__(
        self,
        csv_path: Path | None = None,
        persist_directory: Path | None = None,
        collection_name: str | None = None,
        dataset: str = QUESTIONS_DATASET,
    ) -> None:
        """
        功能:
            初始化向量检索实例，支持 questions 与 poems 两类数据源。
        参数:
            csv_path: 数据集 CSV 路径；不传时根据 dataset 自动选择默认路径。
            persist_directory: 向量数据库持久化目录；不传时默认使用 db/rag_chroma。
            collection_name: Chroma 集合名；不传时根据 dataset 自动生成。
            dataset: 数据集类型，仅允许 "questions" 或 "poems"。
        返回值:
            None: 仅初始化实例状态与向量存储连接。
        """
        project_root = get_project_root()
        if dataset not in {QUESTIONS_DATASET, POEMS_DATASET}:
            raise ValueError(f"Unsupported dataset type: {dataset}")

        self.dataset = dataset

        if csv_path is not None:
            self.csv_path = csv_path
        elif dataset == QUESTIONS_DATASET:
            self.csv_path = project_root / "data" / "questions.CSV"
        else:
            self.csv_path = project_root / "data" / "poems.CSV"

        self.persist_directory = persist_directory or project_root / "db" / "rag_chroma"

        if collection_name is not None:
            self.collection_name = collection_name
        elif dataset == QUESTIONS_DATASET:
            self.collection_name = "poetry_questions"
        else:
            self.collection_name = "poetry_poems"

        self.persist_directory.mkdir(parents=True, exist_ok=True)

        embedding_cfg = load_embedding_config()
        api_key = load_api_key()

        self.embedding_model_name = embedding_cfg["EMBEDDING_MODEL_NAME"]
        self.embedding_model_url = embedding_cfg["EMBEDDING_MODEL_URL"]
        self.embeddings = _build_embedding_client(
            model_name=self.embedding_model_name,
            base_url=self.embedding_model_url,
            api_key=api_key,
        )

        self.vectorstore = self._create_vectorstore()

    def _create_vectorstore(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
        )

    def _collection_count(self) -> int:
        collection = getattr(self.vectorstore, "_collection", None)
        if collection is None:
            return 0

        count_func = getattr(collection, "count", None)
        if not callable(count_func):
            return 0

        count_value = count_func()
        if isinstance(count_value, (int, float)):
            return int(count_value)
        if isinstance(count_value, str) and count_value.isdigit():
            return int(count_value)
        return 0

    def _reset_collection(self) -> None:
        client = chromadb.PersistentClient(path=str(self.persist_directory))

        collection_names: list[str] = []
        for item in client.list_collections():
            if isinstance(item, str):
                collection_names.append(item)
                continue

            name = getattr(item, "name", "")
            if isinstance(name, str) and name:
                collection_names.append(name)

        if self.collection_name in collection_names:
            client.delete_collection(self.collection_name)

        self.vectorstore = self._create_vectorstore()

    def _read_csv(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Missing QA dataset: {self.csv_path}")

        for encoding in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(self.csv_path, encoding=encoding)
            except UnicodeDecodeError:
                continue

        return pd.read_csv(self.csv_path)

    def _build_documents(self) -> tuple[list[Document], list[str]]:
        """
        功能:
            按数据集类型将 CSV 转为向量化文档与稳定 ID。
        参数:
            无。
        返回值:
            tuple[list[Document], list[str]]: 文档列表与对应 ID 列表。
        """
        frame = self._read_csv().fillna("")

        if self.dataset == QUESTIONS_DATASET:
            return self._build_question_documents(frame)
        return self._build_poem_documents(frame)

    def _build_question_documents(self, frame: pd.DataFrame) -> tuple[list[Document], list[str]]:
        """
        功能:
            将 questions.CSV 解析为问题检索文档。
        参数:
            frame: 读取后的 DataFrame，需包含题库相关列。
        返回值:
            tuple[list[Document], list[str]]: 问题文档与唯一 ID 列表。
        """

        required_columns = {"诗人", "作品", "问题", "答案"}
        missing_columns = required_columns - set(frame.columns)
        if missing_columns:
            missing_text = ", ".join(sorted(missing_columns))
            raise ValueError(f"Dataset missing required columns: {missing_text}")

        documents: list[Document] = []
        ids: list[str] = []

        for _, row in frame.iterrows():
            poet = str(row.get("诗人", "")).strip()
            poem = str(row.get("作品", "")).strip()
            question = str(row.get("问题", "")).strip()
            answer = str(row.get("答案", "")).strip()

            if not question or not answer:
                continue

            content = (
                f"诗人：{poet}\n"
                f"作品：{poem}\n"
                f"问题：{question}\n"
                f"答案：{answer}"
            )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "poet": poet,
                        "poem": poem,
                        "question": question,
                        "answer": answer,
                    },
                )
            )

            raw_id = f"{poet}|{poem}|{question}|{answer}"
            ids.append(hashlib.md5(raw_id.encode("utf-8")).hexdigest())

        if not documents:
            raise ValueError("No valid QA records found in dataset.")

        return documents, ids

    def _build_poem_documents(self, frame: pd.DataFrame) -> tuple[list[Document], list[str]]:
        """
        功能:
            将 poems.CSV 解析为诗文检索文档，用于新学/背诵场景。
        参数:
            frame: 读取后的 DataFrame，需包含诗文与解析相关列。
        返回值:
            tuple[list[Document], list[str]]: 诗文文档与唯一 ID 列表。
        """
        required_columns = {"诗人", "作品", "原文", "注释", "译文", "赏析"}
        missing_columns = required_columns - set(frame.columns)
        if missing_columns:
            missing_text = ", ".join(sorted(missing_columns))
            raise ValueError(f"Dataset missing required columns: {missing_text}")

        documents: list[Document] = []
        ids: list[str] = []

        for _, row in frame.iterrows():
            poet = str(row.get("诗人", "")).strip()
            poem = str(row.get("作品", "")).strip()
            dynasty = str(row.get("朝代", "")).strip()
            original = str(row.get("原文", "")).strip()
            notes = str(row.get("注释", "")).strip()
            translation = str(row.get("译文", "")).strip()
            appreciation = str(row.get("赏析", "")).strip()

            if not poem or not original:
                continue

            content = (
                f"诗人：{poet}\n"
                f"作品：{poem}\n"
                f"朝代：{dynasty}\n"
                f"原文：{original}\n"
                f"注释：{notes}\n"
                f"译文：{translation}\n"
                f"赏析：{appreciation}"
            )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "poet": poet,
                        "poem": poem,
                        "dynasty": dynasty,
                        "original": original,
                        "notes": notes,
                        "translation": translation,
                        "appreciation": appreciation,
                    },
                )
            )

            raw_id = f"{poet}|{poem}|{dynasty}|{original}"
            ids.append(hashlib.md5(raw_id.encode("utf-8")).hexdigest())

        if not documents:
            raise ValueError("No valid poem records found in dataset.")

        return documents, ids

    def ensure_index(self, force_rebuild: bool = False) -> int:
        if force_rebuild:
            self._reset_collection()

        if self._collection_count() > 0 and not force_rebuild:
            return self._collection_count()

        documents, ids = self._build_documents()
        self.vectorstore.add_documents(documents=documents, ids=ids)

        if hasattr(self.vectorstore, "persist"):
            self.vectorstore.persist()

        return self._collection_count()

    def retrieve(
        self,
        query: str,
        k: int = 3,
        poet: str | None = None,
        poem: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        功能:
            执行向量检索并统一返回结果字段，兼容题库与诗文库。
        参数:
            query: 检索文本，不能为空字符串。
            k: 返回条数，建议正整数，默认 3。
            poet: 可选诗人过滤条件。
            poem: 可选作品过滤条件。
        返回值:
            list[dict[str, Any]]: 统一结构的检索结果列表。
        """
        query = query.strip()
        if not query:
            return []

        if self._collection_count() == 0:
            self.ensure_index()

        search_filter: dict[str, str] = {}
        if poet:
            search_filter["poet"] = poet
        if poem:
            search_filter["poem"] = poem

        kwargs: dict[str, Any] = {}
        if search_filter:
            kwargs["filter"] = search_filter

        results = self.vectorstore.similarity_search_with_score(query, k=k, **kwargs)

        parsed: list[dict[str, Any]] = []
        for document, score in results:
            metadata = document.metadata or {}
            parsed.append(
                {
                    "poet": str(metadata.get("poet", "")),
                    "poem": str(metadata.get("poem", "")),
                    "question": str(metadata.get("question", "")),
                    "answer": str(metadata.get("answer", "")),
                    "dynasty": str(metadata.get("dynasty", "")),
                    "original": str(metadata.get("original", "")),
                    "notes": str(metadata.get("notes", "")),
                    "translation": str(metadata.get("translation", "")),
                    "appreciation": str(metadata.get("appreciation", "")),
                    "score": float(score),
                    "content": document.page_content,
                }
            )

        return parsed


@lru_cache(maxsize=1)
def get_questions_rag() -> PoetryRAG:
    """Get lazily initialized singleton RAG instance for questions dataset."""
    return PoetryRAG(dataset=QUESTIONS_DATASET)


@lru_cache(maxsize=1)
def get_poems_rag() -> PoetryRAG:
    """Get lazily initialized singleton RAG instance for poems dataset."""
    return PoetryRAG(dataset=POEMS_DATASET)


def ensure_all_indices(force_rebuild: bool = False) -> dict[str, int]:
    """
    功能:
        构建并确保 questions 与 poems 两个向量集合可用。
    参数:
        force_rebuild: True 时强制重建索引；False 时仅在缺失时构建。
    返回值:
        dict[str, int]: 两个集合的文档数量统计。
    """
    question_count = get_questions_rag().ensure_index(force_rebuild=force_rebuild)
    poem_count = get_poems_rag().ensure_index(force_rebuild=force_rebuild)
    return {"questions": question_count, "poems": poem_count}


def retrieve_questions(
    query: str,
    k: int = 3,
    poet: str | None = None,
    poem: str | None = None,
) -> list[dict[str, Any]]:
    """Questions dataset retrieval helper."""
    return get_questions_rag().retrieve(query=query, k=k, poet=poet, poem=poem)


def retrieve_poems(
    query: str,
    k: int = 3,
    poet: str | None = None,
    poem: str | None = None,
) -> list[dict[str, Any]]:
    """Poems dataset retrieval helper."""
    return get_poems_rag().retrieve(query=query, k=k, poet=poet, poem=poem)


def get_default_rag() -> PoetryRAG:
    """Backward-compatible alias of questions RAG instance."""
    return get_questions_rag()


def retrieve(
    query: str,
    k: int = 3,
    poet: str | None = None,
    poem: str | None = None,
) -> list[dict[str, Any]]:
    """Backward-compatible module-level retrieve helper (questions dataset)."""
    return retrieve_questions(query=query, k=k, poet=poet, poem=poem)


def test_rag(query: str = "王维使至塞上表达了什么情感") -> list[dict[str, Any]]:
    """Quick local test for retrieval."""
    rag = get_questions_rag()
    rag.ensure_index()
    return rag.retrieve(query=query, k=3)


if __name__ == "__main__":
    items = test_rag()
    print(json.dumps(items, ensure_ascii=False, indent=2))
