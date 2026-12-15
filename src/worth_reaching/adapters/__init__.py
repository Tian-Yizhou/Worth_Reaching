"""Task adapters: each task's demonstrations, success test, sizes and evaluation
episodes behind one interface (`base.TaskAdapter`), so the method is written once."""

ADAPTERS = {
    "scene": "worth_reaching.adapters.scene:SceneAdapter",
    "cube-double": "worth_reaching.adapters.cube:CubeDoubleAdapter",
}


def adapter(name: str, **settings):
    """The adapter registered under `name`, made with `settings`."""
    from importlib import import_module

    if name not in ADAPTERS:
        raise ValueError(f"No adapter for {name!r}; known: {', '.join(ADAPTERS)}")
    module, attribute = ADAPTERS[name].split(":")
    return getattr(import_module(module), attribute)(**settings)
