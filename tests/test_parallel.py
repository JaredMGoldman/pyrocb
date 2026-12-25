import pytest

import pyrocb


def square(x):
    return x * x


def fails_on_three(x):
    if x == 3:
        raise ValueError("three")
    return x


@pytest.mark.parametrize("workers", [1, 3])
def test_bounded_map(workers):
    expected = [i * i for i in range(50)]
    assert list(pyrocb.bounded_map(square, range(50), workers=workers, ordered=True)) == expected
    assert sorted(pyrocb.bounded_map(square, range(50), workers=workers)) == expected


@pytest.mark.parametrize("workers", [1, 2])
def test_errors_reach_the_caller(workers):
    with pytest.raises(ValueError, match="three"):
        list(pyrocb.bounded_map(fails_on_three, range(6), workers=workers))


def test_run_days_retries_and_reports(tmp_path):
    tries, done = {}, []

    def load(day):
        tries[day] = tries.get(day, 0) + 1
        if day == "bad" or (day == "flaky" and tries[day] == 1):
            raise OSError("server down")
        return day

    failed = pyrocb.run_days(["a", "flaky", "bad", "b"], load, lambda day, data, pool: done.append(data), workers=1)
    assert sorted(done) == ["a", "b", "flaky"]
    assert [str(f[0] if isinstance(f, tuple) else f) for f in failed] == ["bad"]
    assert tries["bad"] == 3
