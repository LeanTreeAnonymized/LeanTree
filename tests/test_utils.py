"""
Tests for utility functions in leantree.utils
"""
import sys
import traceback

from leantree.utils import serialize_exception, deserialize_exception, RemoteException


def test_serialize_basic_exception():
    """Test serializing a basic picklable exception."""
    print("Running test_serialize_basic_exception...")
    exception = ValueError("Test error message")
    result = serialize_exception(exception)

    assert "exception" in result, "Should contain pickled exception"
    assert isinstance(result["exception"], str), "Exception should be base64-encoded string"
    assert len(result["exception"]) > 0, "Exception should not be empty"
    print("✓ test_serialize_basic_exception passed")


def test_deserialize_basic_exception():
    """Test deserializing a basic picklable exception."""
    print("Running test_deserialize_basic_exception...")
    original_exception = ValueError("Test error message")
    serialized = serialize_exception(original_exception)

    deserialized = deserialize_exception(serialized, "Wrapper message")

    assert isinstance(deserialized, RemoteException), "Should return RemoteException"
    assert isinstance(deserialized, RuntimeError), "Should be a RuntimeError subclass"
    assert deserialized.__cause__ is not None, "Should have original exception as cause"
    assert isinstance(deserialized.__cause__, ValueError), "Cause should be ValueError"
    assert str(deserialized.__cause__) == "Test error message", "Cause message should match"
    assert "Wrapper message" in str(deserialized), "Should contain wrapper message"
    assert deserialized.traceback_str is not None, "Should have traceback string"
    print("✓ test_deserialize_basic_exception passed")


def test_round_trip_exception():
    """Test round-trip serialization/deserialization."""
    print("Running test_round_trip_exception...")
    original_exception = RuntimeError("Original error")

    # Serialize
    serialized = serialize_exception(original_exception)

    # Deserialize
    deserialized = deserialize_exception(serialized)

    # Check that the original exception is preserved as cause
    assert deserialized.__cause__ is not None
    assert type(deserialized.__cause__) == type(original_exception)
    assert str(deserialized.__cause__) == str(original_exception)
    print("✓ test_round_trip_exception passed")


def test_deserialize_empty_error_data():
    """Test deserializing when error_data has no exception info."""
    print("Running test_deserialize_empty_error_data...")

    error_data = {}
    deserialized = deserialize_exception(error_data, "Custom error message")

    assert isinstance(deserialized, RemoteException)
    assert isinstance(deserialized, RuntimeError)
    assert str(deserialized) == "Custom error message"
    assert deserialized.__cause__ is None

    print("✓ test_deserialize_empty_error_data passed")


def test_deserialize_default_error_message():
    """Test deserializing with default error message."""
    print("Running test_deserialize_default_error_message...")

    exception = ValueError("Test")
    serialized = serialize_exception(exception)
    deserialized = deserialize_exception(serialized)  # No error_message provided

    assert isinstance(deserialized, RemoteException)
    assert isinstance(deserialized, RuntimeError)
    assert "Error from remote server" in str(deserialized)
    assert deserialized.traceback_str is not None, "Should have traceback string"

    print("✓ test_deserialize_default_error_message passed")


def test_multiple_exception_types():
    """Test serializing/deserializing various exception types."""
    print("Running test_multiple_exception_types...")

    exception_types = [
        ValueError("Value error"),
        TypeError("Type error"),
        KeyError("Key error"),
        IndexError("Index error"),
        FileNotFoundError("File not found"),
        AssertionError("Assertion failed"),
    ]

    for original in exception_types:
        serialized = serialize_exception(original)
        deserialized = deserialize_exception(serialized)

        assert deserialized.__cause__ is not None
        assert type(deserialized.__cause__) == type(original)
        assert str(deserialized.__cause__) == str(original)

    print("✓ test_multiple_exception_types passed")


def test_exception_with_unicode():
    """Test serializing exceptions with unicode characters."""
    print("Running test_exception_with_unicode...")

    exception = ValueError("Error with unicode: 测试 🚀 émoji")
    serialized = serialize_exception(exception)
    deserialized = deserialize_exception(serialized)

    assert deserialized.__cause__ is not None
    assert str(deserialized.__cause__) == "Error with unicode: 测试 🚀 émoji"

    print("✓ test_exception_with_unicode passed")


def run_all_tests():
    """Run all tests sequentially."""
    tests = [
        ("test_serialize_basic_exception", test_serialize_basic_exception),
        ("test_deserialize_basic_exception", test_deserialize_basic_exception),
        ("test_round_trip_exception", test_round_trip_exception),
        ("test_deserialize_empty_error_data", test_deserialize_empty_error_data),
        ("test_deserialize_default_error_message", test_deserialize_default_error_message),
        ("test_multiple_exception_types", test_multiple_exception_types),
        ("test_exception_with_unicode", test_exception_with_unicode),
    ]

    for test_name, test_func in tests:
        print(f"\n{'=' * 60}")
        print(f"Running {test_name}...")
        print(f"{'=' * 60}")

        try:
            # Run the test
            test_func()
            print(f"✓ {test_name} passed")
        except AssertionError as e:
            print(f"\n❌ {test_name} failed with assertion error:")
            print(f"   {e}")
            import traceback
            traceback.print_exc()
            return 1
        except Exception as e:
            print(f"\n❌ {test_name} failed with error:")
            print(f"   {e}")
            import traceback
            traceback.print_exc()
            return 1

    print(f"\n{'=' * 60}")
    print("All tests passed!")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
