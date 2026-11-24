import pytest
from phrase_queries import phrase_search


@pytest.fixture
def sample_index():

    return {
        "health": {
            "d1": [1, 5],
            "d2": [3],
            "d3": [1]
        },

        "care": {
            "d1": [2, 8],
            "d2": [5],
            "d3": [4]
        },

        "system": {
            "d1": [3],
            "d2": [4],
            "d3": [2]
        },

        "patient": {
            "d1": [4],
            "d2": [6]
        }
    }



def test_exact_phrase_match(sample_index):

    result = phrase_search("health care", sample_index)

    assert result == {
        "d1": {
            "starting_positions": [1],
            "token_ranges": [[1, 2]]
        }
    }



def test_multiple_words_phrase(sample_index):

    result = phrase_search("health care system", sample_index)

    assert result == {
        "d1": {
            "starting_positions": [1],
            "token_ranges": [[1, 3]]
        }
    }



def test_phrase_not_found(sample_index):

    result = phrase_search("care health", sample_index)

    assert result == {}



def test_missing_word(sample_index):

    result = phrase_search("health doctor", sample_index)

    assert result == {}


def test_empty_phrase(sample_index):

    result = phrase_search("", sample_index)

    assert result == {}



def test_single_word_phrase(sample_index):

    result = phrase_search("health", sample_index)

    assert result == {
        "d1": {
            "starting_positions": [1, 5],
            "token_ranges": [[1, 1], [5, 5]]
        },
        "d2": {
            "starting_positions": [3],
            "token_ranges": [[3, 3]]
        },
        "d3": {
            "starting_positions": [1],
            "token_ranges": [[1, 1]]
        }
    }



def test_case_insensitivity(sample_index):

    result = phrase_search("HEALTH CARE", sample_index)

    assert result == {
        "d1": {
            "starting_positions": [1],
            "token_ranges": [[1, 2]]
        }
    }


def test_multiple_occurrences(sample_index):

    result = phrase_search("health care", sample_index)

    assert result["d1"]["starting_positions"] == [1]
    assert result["d1"]["token_ranges"] == [[1, 2]]
