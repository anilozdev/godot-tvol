@tool
class_name TvolResourceLoader
extends ResourceFormatLoader

## ResourceFormatLoader for `.tvol` files, so `load("res://x.tvol")` returns a
## TvolAsset. Registered by the editor plugin and by TvolBootstrap at runtime.


func _get_recognized_extensions() -> PackedStringArray:
	return PackedStringArray(["tvol"])


func _handles_type(type: StringName) -> bool:
	return type == &"TvolAsset" or type == &"Resource"


func _get_resource_type(path: String) -> String:
	return "TvolAsset" if path.get_extension().to_lower() == "tvol" else ""


func _load(path: String, _original_path: String, _use_sub_threads: bool, _cache_mode: int) -> Variant:
	return TvolAsset.load_from_file(path)
