"""
Test to verify that Gemini models are recognized as reasoning models when using OpenAI-compatible endpoints.

This test ensures that when Gemini models (gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite)
are used through an OpenAI-compatible endpoint like gemini-cli-openai, they are properly recognized
as reasoning models and the reasoning_effort parameter is applied.
"""

import pytest

from browser_use.llm.openai.chat import ChatOpenAI


class TestGeminiReasoningModels:
	"""Test Gemini model recognition as reasoning models."""

	@pytest.mark.parametrize(
		'model_name',
		[
			'gemini-2.5-pro',
			'gemini-2.5-flash',
			'gemini-2.5-flash-lite',
		],
	)
	def test_gemini_models_in_reasoning_list(self, model_name):
		"""Test that Gemini models are in the default reasoning_models list."""
		llm = ChatOpenAI(model=model_name, api_key='dummy-key')

		assert llm.reasoning_models is not None, 'reasoning_models should not be None'
		assert model_name in llm.reasoning_models, f'{model_name} should be in reasoning_models list'

	@pytest.mark.parametrize(
		'model_name',
		[
			'gemini-2.5-pro',
			'gemini-2.5-flash',
			'gemini-2.5-flash-lite',
		],
	)
	def test_gemini_model_detection_logic(self, model_name):
		"""Test that Gemini models are detected as reasoning models by the logic in ainvoke."""
		llm = ChatOpenAI(model=model_name, api_key='dummy-key', reasoning_effort='low')

		# Check if the model would be detected as a reasoning model
		# This mirrors the logic used in the ainvoke method
		is_reasoning_model = llm.reasoning_models and any(str(m).lower() in str(llm.model).lower() for m in llm.reasoning_models)

		assert is_reasoning_model, f'{model_name} should be detected as a reasoning model'

	def test_openai_reasoning_models_still_present(self):
		"""Ensure that adding Gemini models doesn't remove OpenAI reasoning models."""
		llm = ChatOpenAI(model='o1', api_key='dummy-key')

		assert llm.reasoning_models is not None
		openai_models = ['o1', 'o1-pro', 'o3', 'o3-mini', 'o3-pro', 'o4-mini', 'gpt-5', 'gpt-5-mini', 'gpt-5-nano']

		for model in openai_models:
			assert model in llm.reasoning_models, f'{model} should still be in reasoning_models list'

	def test_gemini_model_with_custom_base_url(self):
		"""Test Gemini model configuration with custom base_url (e.g., gemini-cli-openai endpoint)."""
		llm = ChatOpenAI(
			model='gemini-2.5-flash',
			base_url='https://example.workers.dev/v1',
			api_key='dummy-key',
			reasoning_effort='medium',
		)

		assert llm.model == 'gemini-2.5-flash'
		assert llm.base_url == 'https://example.workers.dev/v1'
		assert llm.reasoning_effort == 'medium'
		assert 'gemini-2.5-flash' in llm.reasoning_models

	def test_reasoning_effort_values(self):
		"""Test that different reasoning_effort values are accepted for Gemini models."""
		valid_efforts = ['low', 'medium', 'high']

		for effort in valid_efforts:
			llm = ChatOpenAI(
				model='gemini-2.5-pro',
				api_key='dummy-key',
				reasoning_effort=effort,  # type: ignore
			)
			assert llm.reasoning_effort == effort, f'reasoning_effort should be {effort}'
