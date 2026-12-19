@tool
extends EditorPlugin

## Registers the .tvol ResourceFormatLoader for the editor. The demo project
## also registers it at runtime through the TvolBootstrap autoload.

var _loader: ResourceFormatLoader


func _enter_tree() -> void:
	_loader = preload("res://addons/tvol/tvol_resource_loader.gd").new()
	ResourceLoader.add_resource_format_loader(_loader, true)
