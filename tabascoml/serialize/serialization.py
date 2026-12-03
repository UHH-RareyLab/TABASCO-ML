import pathlib
import yaml
from importlib import import_module
import copy
from typing import Iterable, Dict, List
import numpy as np
import shutil
from enum import Enum, EnumMeta


class CustomSafeLoader(yaml.SafeLoader):
    """Custom YAML safe loader supporting tuples, sets, numpy dtypes, and paths."""

    def construct_tuple(self, node):
        """Construct a tuple from a YAML node.

        Args:
            node: YAML node to construct.

        Returns:
            tuple: Constructed tuple.
        """
        return tuple(self.construct_sequence(node))

    def construct_set(self, node):
        """Construct a set from a YAML node.

        Args:
            node: YAML node to construct.

        Returns:
            set: Constructed set.
        """
        return set(self.construct_sequence(node))

    def construct_type(self, node):
        """Construct a numpy dtype from a YAML node.

        Args:
            node: YAML node to construct.

        Returns:
            numpy dtype: Constructed numpy dtype.
        """
        return np.dtype(self.construct_scalar(node)).type

    def construct_path(self, node):
        """Construct a pathlib.Path from a YAML node.

        Args:
            node: YAML node to construct.

        Returns:
            pathlib.Path: Constructed path.
        """
        return pathlib.Path(self.construct_scalar(node))


# Add the constructor for tuples
CustomSafeLoader.add_constructor("!tuple", CustomSafeLoader.construct_tuple)
# Add the constructor for numpy types
CustomSafeLoader.add_constructor("!npdtype", CustomSafeLoader.construct_type)
# Add the constructor for pathlib paths
CustomSafeLoader.add_constructor("!pathlibpath", CustomSafeLoader.construct_path)
# Add sets
CustomSafeLoader.add_constructor("!set", CustomSafeLoader.construct_set)


class CustomSafeDumper(yaml.SafeDumper):
    """Custom YAML safe dumper supporting tuples, sets, numpy dtypes, and paths."""

    def represent_tuple(self, data):
        """Represent a tuple as a YAML sequence."""
        return self.represent_sequence("!tuple", data)

    def represent_type(self, data):
        """Represent a numpy dtype as a YAML scalar."""
        return self.represent_scalar("!npdtype", np.dtype(data).name)

    def represent_path(self, data):
        """Represent a pathlib.Path as a YAML scalar."""
        return self.represent_scalar("!pathlibpath", str(data))

    def represent_set(self, data):
        """Represent a set as a YAML sequence."""
        return self.represent_sequence("!set", data)


# Add the representation for tuples
CustomSafeDumper.add_representer(tuple, CustomSafeDumper.represent_tuple)
# Add the representation for numpy types
CustomSafeDumper.add_representer(type, CustomSafeDumper.represent_type)
# Add the representation for pathlib paths
CustomSafeDumper.add_representer(pathlib.Path, CustomSafeDumper.represent_path)
CustomSafeDumper.add_representer(pathlib.PosixPath, CustomSafeDumper.represent_path)
# set
CustomSafeDumper.add_representer(set, CustomSafeDumper.represent_set)


def __serialize_serializable_object(
    obj: object, path: pathlib.Path, name: str
) -> str:
    """Serialize an object that implements the serializable interface.

    Creates a directory the serializable object can be serialized
    into and runs serialization using this directory.

    Args:
        obj: Object to be serialized.
        path: Path into which serialization is currently being performed.
        name: Name to save the object under.

    Returns:
        "serialized" marking an object as serialized.

    Raises:
        AttributeError: If the object does not implement serializable_serialize_class.
    """
    inner_path = pathlib.Path(path, name)
    inner_path.mkdir(exist_ok=False, parents=False)
    try:
        obj.serializable_serialize_class(inner_path, save_name=name)
    except AttributeError:
        shutil.rmtree(inner_path)
        raise
    return "serialized"


def __serialize_serializable_dictionary(
    serial_dict: dict, path: pathlib.Path, name: str
) -> dict:
    """Serialize a dictionary of serializable objects.

    Args:
        serial_dict: Dictionary to be serialized.
        path: Path to save into.
        name: Name of the dictionary.

    Returns:
        Dictionary with serialized entries.

    Raises:
        ValueError: If the dictionary is empty.
    """
    if len(serial_dict) == 0:
        raise ValueError("Do not serialize dictionaries of length 0")
    serials = dict()
    for key, value in serial_dict.items():
        inner_path = pathlib.Path(path, name, f"{name}_{key}")
        inner_path.mkdir(exist_ok=False, parents=True)
        serials[key] = __serialize_object(value, f"{name}_{key}", inner_path)
    return serials


def __serialize_serializable_sequence(
    seq: Iterable, path: pathlib.Path, name: str
) -> Iterable[str]:
    """Serialize a sequence of serializable objects.

    Creates a directory the serializable objects can be serialized
    into and runs serialization using this directory. Each entry
    in the iterable is performed individually.

    Args:
        seq: Sequence to be serialized.
        path: Path to serialize into.
        name: Name of the sequence.

    Returns:
        Iterable containing the serialized representations of all entries.

    Raises:
        ValueError: If the sequence is empty.
    """
    if len(seq) == 0:
        raise ValueError("Do not serialize sequences of length 0")
    serials = []
    for i, it_seq in enumerate(seq):
        inner_path = pathlib.Path(path, name, f"{name}_{i}")
        inner_path.mkdir(exist_ok=False, parents=True)
        serials.append(__serialize_object(it_seq, f"{name}_{i}", inner_path))
    return seq.__class__(serials)


def __serialize_object(
    obj: object, name: str, path: pathlib.Path
) -> object:
    """Serialize a single object to disk.

    Handles basic Python types, numpy arrays, serializable objects,
    dictionaries, and sequences.

    Args:
        obj: Object to serialize.
        name: Name of the object.
        path: Path to save to.

    Returns:
        The serialized representation (marker string or original object).
    """
    if (
        obj is None
        or isinstance(obj, str)
        or isinstance(obj, int)
        or isinstance(obj, float)
        or isinstance(obj, bool)
        or (isinstance(obj, type) and isinstance(np.dtype(obj), np.dtype))
        or isinstance(obj, pathlib.Path)
    ) and not isinstance(obj, EnumMeta):
        return obj
    if isinstance(obj, np.ndarray):
        with open(pathlib.Path(path, f"{name}.npy"), "wb") as f:
            np.save(f, obj, allow_pickle=False)
        return "serialized_array"
    # try to serialize as serializable object
    try:
        return __serialize_serializable_object(obj, path, name)
    except AttributeError:
        pass
    try:
        return __serialize_serializable_dictionary(obj, path, name)
    except AttributeError:
        pass
    except ValueError:
        pass
    try:
        return __serialize_serializable_sequence(obj, path, name)
    except Exception:
        return obj


def __serialize_enum(
    cls, path: pathlib.Path, save_name: str | None = None
) -> None:
    """Serialize an Enum class to disk.

    Args:
        cls: The enum class to serialize.
        path: Path to serialize to.
        save_name: Name to save the enum under. Defaults to class qualname.

    Raises:
        FileExistsError: If there is already an object saved at the path.
        ValueError: If serialization of the enum configuration fails.
    """
    if save_name is None:
        save_name = cls.__qualname__
    info_file = pathlib.Path(path, f"{save_name}.info")
    if info_file.exists():
        raise FileExistsError(f"The is already an object saved with {info_file}")
    module = cls.__module__

    config = cls.get_config().copy()
    config = __perform_serializations(config, path)

    with open(info_file, "w") as f:
        f.write(cls.__qualname__ + "\n")
        f.write(module + "\n")

    with open(pathlib.Path(path, f"{save_name}.yaml"), "w") as f:
        try:
            yaml.dump(config, f, Dumper=CustomSafeDumper)
        except TypeError as e:
            raise ValueError(
                f"The object ({cls}) could not be "
                "serialized. This probably means it "
                "contained objects that are not basic "
                "python types and not serializable. "
                f"Dict:\n{config}"
            ) from e


def __perform_serializations(config: dict, path: pathlib.Path) -> dict:
    """Serialize a dictionary's values to YAML-compatible form.

    Args:
        config: Dictionary representation of an object.
        path: Path to save into.

    Returns:
        YAML-compatible dictionary with serialized values.
    """
    for name, obj in config.items():
        config[name] = __serialize_object(obj, name, path)
    return config


def __serialize_class(
    self, path: pathlib.Path, save_name: str | None = None
) -> None:
    """Serialize a serializable class instance to disk.

    This method is injected into classes decorated with @serializable.

    Args:
        self: The instance to serialize.
        path: Path to save into.
        save_name: Name to save as. Defaults to class qualname.

    Raises:
        FileExistsError: If there is already a saved instance at the path.
        ValueError: If serialization of a component fails.
    """
    info_file = pathlib.Path(path, f"{save_name}.info")
    if info_file.exists():
        raise FileExistsError(f"The is already an object saved with {info_file}")
    cls = self.__class__.__qualname__
    if save_name is None:
        save_name = cls
    module = self.__class__.__module__

    config = copy.copy(self.get_config())
    serializations_path = pathlib.Path(path, save_name)
    serializations_path.mkdir(exist_ok=False, parents=False)
    config = __perform_serializations(config, serializations_path)

    with open(info_file, "w") as f:
        f.write(cls + "\n")
        f.write(module + "\n")

    with open(pathlib.Path(path, f"{save_name}.yaml"), "w") as f:
        try:
            yaml.dump(config, f, Dumper=CustomSafeDumper)
        except Exception as e:
            raise ValueError(
                f"The object ({self}) could not be "
                "serialized. This probably means it "
                "contained objects that are not basic "
                "python types and not serializable. "
                f"Dict:\n{config}"
            ) from e


def __get_serialized_class(
    serialization_path: pathlib.Path, save_name: str
) -> type:
    """Get the class of an object that was serialized at the given path.

    Args:
        serialization_path: Path where an object was saved.
        save_name: Name under which the object was saved.

    Returns:
        The class type.

    Raises:
        ImportError: If importing the saved class fails.
    """
    with open(pathlib.Path(serialization_path, f"{save_name}.info")) as f:
        content = f.readlines()
    saved_class = content[0][:-1]
    package = content[1][:-1]
    try:
        module = import_module(package)
        saved_cls = getattr(module, saved_class)
    except RuntimeError:
        raise ImportError(
            f"Could not get class {saved_class} "
            f"because import from {package} failed!"
        )
    return saved_cls


def __deserialize_dictionary(
    key: str, value: dict, serialization_path: pathlib.Path
) -> Dict[str, object]:
    """Deserialize a dictionary of serialized objects.

    Args:
        key: Name of the attribute.
        value: Serialized dictionary.
        serialization_path: Path to the serialized value.

    Returns:
        Deserialized dictionary.

    Raises:
        ValueError: If the dictionary did not contain a serialized entry.
    """
    deserialized = dict()
    for it_key, it_value in value.items():
        inner_path = pathlib.Path(serialization_path, key, f"{key}_{it_key}")
        deserialized[it_key] = __deserialize_object(
            f"{key}_{it_key}", it_value, inner_path
        )
    return deserialized


def __deserialize_iterable(
    key: str, value: object, serialization_path: pathlib.Path
) -> Iterable[object] | str:
    """Deserialize an iterable of serialized objects.

    Args:
        key: Name of the attribute.
        value: Serialized iterable or string.
        serialization_path: Path to the serialized value.

    Returns:
        Deserialized iterable, or the original string if value is a string.

    Raises:
        ValueError: If the iterable did not contain a serialized entry.
    """
    if isinstance(value, str):
        return value
    deserialized_it = []
    for i, it_value in enumerate(value):
        inner_path = pathlib.Path(serialization_path, key, f"{key}_{i}")
        deserialized_it.append(__deserialize_object(f"{key}_{i}", it_value, inner_path))
    return value.__class__(deserialized_it)


def __deserialize_object(
    key: str, value: object, serialization_path: pathlib.Path
) -> object:
    """Deserialize a serialized object using the appropriate method.

    Handles serialized objects, numpy arrays, dictionaries, and iterables.

    Args:
        key: Name of the attribute.
        value: Serialized value.
        serialization_path: Path to the serialized value.

    Returns:
        Deserialized object.
    """
    if value == "serialized":
        inner_path = pathlib.Path(serialization_path, key)
        return load_serializable_object(inner_path, key)
    if value == "serialized_array":
        with open(pathlib.Path(serialization_path, f"{key}.npy"), "rb") as f:
            restored = np.load(f, allow_pickle=False)
            return restored
    try:
        return __deserialize_dictionary(key, value, serialization_path)
    except Exception:
        pass
    try:
        return __deserialize_iterable(key, value, serialization_path)
    except Exception:
        pass
    # fallback, once the object was not iterable or serialized anymore
    return value


def __deserialize_class(
    serialization_path: pathlib.Path, save_name: str, *positional
) -> object:
    """Deserialize a saved object from disk.

    This method is injected into classes decorated with @serializable.

    Args:
        serialization_path: Path where the object was saved.
        save_name: Name of the saved class.
        *positional: Positional arguments passed to from_config.

    Returns:
        Deserialized object.
    """
    saved_cls = __get_serialized_class(serialization_path, save_name)
    with open(pathlib.Path(serialization_path, f"{save_name}.yaml")) as f:
        dictionary = yaml.load(f, Loader=CustomSafeLoader)

    for key, value in dictionary.items():
        dictionary[key] = __deserialize_object(
            key, value, pathlib.Path(serialization_path, save_name)
        )
    return saved_cls.from_config(*positional, dictionary)


def serializable(cls):
    """Decorator to make a class serializable.

    This decorator can be used to make any class serializable, with the
    constraint that only serializable objects and basic Python types can
    be required to reconstruct the object. Any class that should become
    serializable can simply be decorated with @serializable and implement
    the from_config and get_config methods. It will then be automatically
    serialized and deserialized by any serializable objects that use it.

    The decorated class must implement:
        - get_config(): Return a dict representation of the instance.
        - from_config(cls, config): Reconstruct an instance from a dict.

    Returns:
        The class with serialization methods attached.

    Raises:
        AttributeError: If the class does not implement get_config or from_config.
    """
    setattr(cls, "serializable", True)
    setattr(cls, "serializable_serialize_class", __serialize_class)
    setattr(cls, "serializable_deserialize_class", staticmethod(__deserialize_class))
    setattr(
        cls, "_serializable_get_serialized_class", staticmethod(__get_serialized_class)
    )
    if not hasattr(cls, "get_config"):
        raise AttributeError(f"{cls} has no function get_config")
    if not hasattr(cls, "from_config"):
        raise AttributeError(f"{cls} has no function from_config")
    return cls


def serializable_enum(cls):
    """Decorator to make an Enum class serializable.

    Since Enums are passed as classes instead of as objects, we do not
    have access to the object internally. This decorator works around
    this by making serializable_serialize_class a classmethod, which
    can then be called with a class instead of an object.

    The decorated class must implement:
        - get_config(): Return a dict representation.
        - from_config(cls, config): Reconstruct the enum.

    Returns:
        The Enum class with serialization methods attached.

    Raises:
        AssertionError: If the class does not implement get_config or from_config.
    """
    setattr(cls, "serializable", True)
    setattr(cls, "serializable_serialize_class", classmethod(__serialize_enum))
    setattr(cls, "serializable_deserialize_class", staticmethod(__deserialize_class))
    setattr(
        cls, "_serializable_get_serialized_class", staticmethod(__get_serialized_class)
    )
    assert hasattr(cls, "get_config")
    assert hasattr(cls, "from_config")
    return cls


@serializable
class ValueSerializableEnum(Enum):
    """An enum class whose values can be serialized by @serializable."""

    def get_config(self) -> dict:
        """Return the configuration dictionary for serialization."""
        return {"value": self.value}

    @classmethod
    def from_config(cls, config: dict):
        """Reconstruct the enum from a configuration dictionary."""
        return cls(config["value"])


@serializable
class SerializableObject:
    """Base class for objects that can be serialized by @serializable."""

    @classmethod
    def from_config(cls, config: dict):
        """Reconstruct the object from a configuration dictionary."""
        return cls(**config)

    def get_config(self):
        """Return the configuration dictionary for serialization."""
        return dict()


@serializable_enum
class SerializableEnum(Enum):
    """Base enum class that can be serialized by @serializable_enum."""

    @classmethod
    def get_config(cls):
        """Return the configuration dictionary for serialization."""
        return dict()

    @classmethod
    def from_config(cls, config):
        """Reconstruct the enum from a configuration dictionary."""
        return cls


def load_serializable_object(
    path: pathlib.Path, name: str, *args, **kwargs
) -> object:
    """Load a serializable object from disk.

    Args:
        path: Path where the object was saved.
        name: Name under which the object was saved.
        *args: Positional arguments passed to from_config.
        **kwargs: Keyword arguments passed to from_config.

    Returns:
        The deserialized object.
    """
    return SerializableObject.serializable_deserialize_class(
        path, name, *args, **kwargs
    )
