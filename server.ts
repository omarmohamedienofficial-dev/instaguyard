import express from 'express';
import cors from 'cors';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';
import { createServer as createViteServer } from 'vite';

async function startServer() {
  const app = express();
  const PORT = 3000;

  const isProduction = process.env.NODE_ENV === 'production';
  
  if (!process.env.GEMINI_API_KEY) {
    console.error('CRITICAL: GEMINI_API_KEY is missing from environment variables.');
    process.exit(1);
  }

  // Strict CORS configuration
  app.use(cors({
    origin: isProduction ? (process.env.APP_URL || false) : '*',
    methods: ['GET', 'POST'],
    allowedHeaders: ['Content-Type']
  }));
  
  // Prevent massive payload attacks
  app.use(express.json({ limit: '5mb' }));

  // In-memory rate limiter to prevent API abuse
  const rateLimitMap = new Map<string, { count: number, resetTime: number }>();
  const rateLimiter = (req: express.Request, res: express.Response, next: express.NextFunction) => {
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const now = Date.now();
    const windowMs = 60 * 1000; // 1 minute
    const maxRequests = 60; // Max 60 requests per minute per IP

    let record = rateLimitMap.get(ip);
    if (!record || now > record.resetTime) {
      record = { count: 0, resetTime: now + windowMs };
    }

    record.count += 1;
    rateLimitMap.set(ip, record);

    if (record.count > maxRequests) {
      return res.status(429).json({ error: 'Too many requests. Please slow down.' });
    }
    next();
  };

  app.use('/api/', rateLimiter);

  const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

  app.post('/api/classify', async (req, res) => {
    try {
      const { usernames } = req.body;
      if (!usernames || !Array.isArray(usernames)) {
        return res.status(400).json({ error: 'Invalid input: usernames array is required.' });
      }

      if (usernames.length === 0) {
        return res.json([]);
      }

      if (usernames.length > 100) {
        return res.status(400).json({ error: 'Payload too large: maximum 100 usernames per batch.' });
      }

      const prompt = `
        You are an advanced social media analytics AI specializing in Instagram account classification. 
        Your goal is to distinguish between "Public Entities" (celebrities, brands, public figures, businesses) and "Personal Accounts".

        CRITICAL: Default to "Personal Account" (isPublicFigure: false) unless there is strong evidence otherwise. 
        We want to MINIMIZE false positives (marking a regular person as a public figure).

        Classification Signals for Public Entities (isPublicFigure: true):
        1. Global Recognition: Usernames of famous people, major athletes, global brands, or household names (e.g., "nike", "leomessi", "zara").
        2. High-Intent Business Keywords: Handles containing "official", "verified", "support", "shop", "store", "press", "news", "booking", "management".
        3. Professional Branding: Clean, short, or highly specific professional handles (e.g., "dr_smith_ortho", "dj_khaled").
        4. Community/Niche Hubs: Accounts like "daily_memes", "best_of_nature", "tech_updates".

        Classification Signals for Personal Accounts (isPublicFigure: false):
        1. Personal Name Patterns: Use of first/last names, often with numbers or underscores (e.g., "sarah_jones_88", "mike.t.123").
        2. Hobbyist vs. Business: A username like "jane_photography" might just be a hobbyist. Unless it looks like a professional studio, lean towards Personal.
        3. Fan Accounts: Accounts like "selena_gomez_fanpage" are usually personal/fan-run, not the entity itself. Mark as Personal unless it's a massive verified hub.
        4. Obscurity: If the username is cryptic or looks like a private handle (e.g., "x_shadow_runner_x"), it is Personal.

        For each username, provide:
        - isPublicFigure: true ONLY if it is clearly a brand, celebrity, or public entity.
        - confidence: 0 to 100.
        - category: Be specific (e.g., "Actor", "Global Brand", "Local Business", "Influencer", "Normal User").

        Usernames:
        ${usernames.join('\n')}
      `;

      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: prompt,
        config: {
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                username: { type: Type.STRING },
                isPublicFigure: { type: Type.BOOLEAN },
                confidence: { type: Type.NUMBER },
                category: { type: Type.STRING }
              },
              required: ["username", "isPublicFigure", "confidence", "category"]
            }
          }
        }
      });

      const result = JSON.parse(response.text || '[]');
      if (!Array.isArray(result)) {
        throw new Error('Invalid response format from AI');
      }
      res.json(result);
    } catch (error: any) {
      console.error('Classification error:', error);
      const status = error.status || 500;
      const message = error.message || 'Failed to classify usernames';
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/deep-classify', async (req, res) => {
    try {
      const { username } = req.body;
      if (!username || typeof username !== 'string') {
        return res.status(400).json({ error: 'Invalid input: username string is required.' });
      }

      if (username.length > 30) {
        return res.status(400).json({ error: 'Invalid input: username exceeds maximum length.' });
      }

      const prompt = `
        You are an advanced social media analytics AI. Perform an exhaustive analysis on the Instagram username "${username}".
        Your mission is to determine if this is a "Public Entity" (Celebrity, Brand, Public Figure, Business) or a "Personal Account".

        THINKING STEPS:
        1. Analyze the linguistic structure of the handle.
        2. Search your internal knowledge for entities associated with this specific handle.
        3. Evaluate if the handle is "Generic" (Personal) or "Branded" (Public).
        4. Consider if it could be a fan account or a hobbyist (usually Personal).

        CRITICAL: We must avoid false positives. If there is any doubt, classify as a Personal Account.

        Provide:
        - isPublicFigure: true or false
        - confidence: 0 to 100
        - category: A specific category (e.g., "Musician", "E-commerce Brand", "Normal User")
      `;

      const response = await ai.models.generateContent({
        model: 'gemini-3.1-pro-preview',
        contents: prompt,
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.HIGH },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              username: { type: Type.STRING },
              isPublicFigure: { type: Type.BOOLEAN },
              confidence: { type: Type.NUMBER },
              category: { type: Type.STRING }
            },
            required: ["username", "isPublicFigure", "confidence", "category"]
          }
        }
      });

      const result = JSON.parse(response.text || '{}');
      if (typeof result !== 'object' || !result.username) {
        throw new Error('Invalid response format from AI');
      }
      res.json(result);
    } catch (error: any) {
      console.error('Deep classification error:', error);
      const status = error.status || 500;
      const message = error.message || 'Failed to deep classify username';
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
