extends Node

## Runtime registration of the .tvol loader. Add this autoload (or call
## TvolBootstrap.register_loader() yourself) to load .tvol files as TvolAsset
## resources with load()/ResourceLoader in a running game.

static var _registered := false
static var _loader: ResourceFormatLoader


func _ready() -> void:
	register_loader()


static func register_loader() -> void:
	if _registered:
		return
	_loader = TvolResourceLoader.new()
	ResourceLoader.add_resource_format_loader(_loader, true)
	_registered = true


static func unregister_loader() -> void:
	if not _registered:
		return
	ResourceLoader.remove_resource_format_loader(_loader)
	_loader = null
	_registered = false
