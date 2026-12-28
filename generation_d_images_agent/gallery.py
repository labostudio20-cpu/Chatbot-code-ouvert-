"""Local image gallery with deterministic IDs and JSON sidecars."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
def save_generation(image_bytes:bytes,prompt:str,metadata:dict,root:str|Path|None=None)->dict:
    if not isinstance(image_bytes,bytes) or not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("La galerie accepte uniquement un PNG valide.")
    if root is None:
        home=Path(os.environ.get("BRAINHUB_HOME",Path.home()/".chatbot-code-ouvert")).expanduser()
        root=home/"image_gallery"
    directory=Path(root).expanduser().resolve()
    directory.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256((prompt+json.dumps(metadata,sort_keys=True,ensure_ascii=False)).encode("utf-8")).hexdigest()[:16]
    image_path=directory/f"{identity}.png"
    meta_path=directory/f"{identity}.json"
    image_path.write_bytes(image_bytes)
    record={"id":identity,"prompt":prompt,"image":image_path.name,"metadata":metadata}
    meta_path.write_text(json.dumps(record,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")
    manifest_path=directory/"manifest.json"
    try:
        old=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"entries":[]}
    except (OSError,json.JSONDecodeError):
        old={"entries":[]}
    entries=[item for item in old.get("entries",[]) if item.get("id")!=identity]
    entries.append({"id":identity,"prompt":prompt,"image":image_path.name,"metadata_file":meta_path.name})
    entries.sort(key=lambda item:item["id"])
    manifest_path.write_text(json.dumps({"schema":1,"entries":entries},ensure_ascii=False,indent=2),encoding="utf-8")
    return {"id":identity,"filename":image_path.name,"metadata_file":meta_path.name,"directory":str(directory)}
