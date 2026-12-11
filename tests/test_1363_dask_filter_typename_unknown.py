# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import awkward
import pytest
import skhep_testdata

import uproot

dask = pytest.importorskip("dask")
da = pytest.importorskip("dask.array")


def not_unknown(typename: str) -> bool:
    return typename != "unknown"


@pytest.mark.parametrize("open_files", [True, False])
@pytest.mark.parametrize(
    ("full_paths", "expected_fields"),
    [(False, ["a", "b"]), (True, ["whatever/a", "whatever/b"])],
)
def test_dask_filter_typename_excludes_unknown_under_asgrouped(
    open_files, full_paths, expected_fields
):
    path = skhep_testdata.data_path("uproot-issue-275-split1.root")
    spec = f"{path}:T"

    with uproot.open(path) as f:
        eager = f["T"].arrays(filter_typename=not_unknown)
        virt = f["T"].arrays(filter_typename=not_unknown, virtual=True)

    lazy = uproot.dask(
        spec,
        filter_typename=not_unknown,
        open_files=open_files,
        full_paths=full_paths,
    )
    assert lazy.fields == expected_fields
    computed = lazy.compute()
    assert [computed[f].tolist() for f in expected_fields] == [
        eager[f].tolist() for f in eager.fields
    ]
    assert awkward.array_equal(eager, awkward.materialize(virt))


@pytest.mark.parametrize("open_files", [True, False])
def test_dask_numpy_filter_typename_excludes_unknown_under_asgrouped(open_files):
    path = skhep_testdata.data_path("uproot-issue-275-split1.root")
    spec = f"{path}:T"

    with uproot.open(path) as f:
        eager = f["T"].arrays(filter_typename=not_unknown, library="np")

    lazy = uproot.dask(
        spec,
        filter_typename=not_unknown,
        library="np",
        open_files=open_files,
    )
    assert set(lazy) == set(eager)
    computed = dask.compute(lazy, scheduler="synchronous")[0]
    for key in eager:
        assert computed[key].tolist() == eager[key].tolist()


def test_dask_nested_asgrouped_with_unknown_descendant_and_filter():
    path = skhep_testdata.data_path("uproot-issue-123b.root")
    spec = f"{path}:MetaData"
    names = [
        "FileMetaDataAux.",
        "FileMetaDataAux./FileMetaDataAux.productionRelease",
        "FileMetaDataAux./FileMetaDataAux.dataType",
    ]

    with uproot.open(path) as f:
        eager = f["MetaData"].arrays(
            filter_name=names,
            filter_typename=not_unknown,
        )

    lazy = uproot.dask(
        spec,
        filter_name=names,
        filter_typename=not_unknown,
    )
    assert lazy.fields == eager.fields
    assert awkward.array_equal(eager, lazy.compute())


def test_dask_without_filter_still_raises_unknown_interpretation():
    path = skhep_testdata.data_path("uproot-issue-275-split1.root")
    with pytest.raises(uproot.interpretation.identify.UnknownInterpretation):
        uproot.dask(f"{path}:T")
