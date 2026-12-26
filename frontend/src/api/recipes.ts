import { apiRequest } from '../api';
import type { RecipeLaunchResponse } from '../types';

export async function launchRecipe(
  recipeId: string,
  sessionName = 'main',
  sessionId?: string | null
): Promise<RecipeLaunchResponse> {
  const payload: Record<string, unknown> = {
    session_name: sessionName,
    confirmed: true,
    ...(sessionId ? { session_id: sessionId } : {}),
  };
  const res = await apiRequest<Record<string, unknown>>(
    `/api/v1/recipes/${encodeURIComponent(recipeId)}/launch`,
    { method: 'POST', body: JSON.stringify(payload) }
  );
  return {
    ok: Boolean(res.ok ?? true),
    recipe_id: String(res.recipe_id ?? recipeId),
    status: String(res.status ?? 'deploying'),
    error: res.error ? String(res.error) : null,
  };
}
