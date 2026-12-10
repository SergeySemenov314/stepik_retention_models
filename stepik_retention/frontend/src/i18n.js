import React, { createContext, useContext, useEffect, useState } from 'react';

export const LANGS = ['ru', 'en'];
export const DEFAULT_LANG = 'ru';
const STORAGE_KEY = 'lang';

// Порядок выбора языка: ?lang= в адресе → сохранённый выбор → русский.
// Параметр в адресе имеет приоритет, чтобы ссылкой можно было открыть
// конкретную языковую версию независимо от прошлого выбора.
export function detectLang() {
  if (typeof window === 'undefined') return DEFAULT_LANG;
  const fromQuery = new URLSearchParams(window.location.search).get('lang');
  if (fromQuery && LANGS.includes(fromQuery.toLowerCase())) {
    return fromQuery.toLowerCase();
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && LANGS.includes(saved)) return saved;
  } catch (e) {
    /* localStorage недоступен — молча берём язык по умолчанию */
  }
  return DEFAULT_LANG;
}

const DICT = {
  ru: {
    locale: 'ru-RU',
    title: 'Stepik Retention Model',
    subtitle: 'Предсказание прохождения онлайн курса пользователем по его активности за 3 дня',
    infoBtn: 'Как модель создавалась?',
    modalTitle: 'Как создавалась модель',
    close: 'Закрыть',
    loadingUsers: 'Загрузка списка пользователей...',
    actionMain: 'Нажмите кнопку — модель выберет случайного пользователя и предскажет, пройдёт ли он курс до конца',
    usersFrom: 'пользователей курса',
    courseName: '«Анализ данных в R»',
    onStepik: 'на Stepik',
    loading: '⏳ Загрузка...',
    randomUser: '🎲 Случайный пользователь',
    user: 'Пользователь',
    modelPrediction: 'Прогноз модели',
    willComplete: 'Пройдёт курс',
    willNotComplete: 'Не пройдёт курс',
    probability: 'Вероятность прохождения',
    userData: 'Данные о пользователе за первые 3 дня',
    loadUsersError: 'Не удалось загрузить список пользователей',
    requestError: 'Ошибка запроса',
    features: {
      days: 'Дней активности',
      steps_tried: 'Шагов с попытками',
      correct: 'Правильных ответов',
      wrong: 'Неправильных ответов',
      correct_ratio: 'Доля правильных',
      viewed: 'Просмотрено шагов',
      passed: 'Пройдено шагов',
      view_to_pass_ratio: 'Конверсия просмотр→прохождение',
      first_try_ratio: 'Доля с первой попытки',
      active_hours: 'Часов активности',
      last_sub_correct: 'Последний ответ правильный',
      attempts_per_step: 'Попыток на шаг',
      first_day_ratio: 'Доля активности в 1-й день',
      'view_to_pass_ratio active_hours': 'view_to_pass × active_hours',
      'days first_try_ratio': 'days × first_try_ratio',
      'wrong viewed': 'wrong × viewed',
      'days wrong': 'days × wrong',
      'wrong^2': 'wrong²',
      'steps_tried viewed': 'steps_tried × viewed',
    },
    description: [
      {
        title: 'Исходные данные',
        text: (
          <>
            На старте были только сырые логи действий пользователей курса{' '}
            <a href="https://stepik.org/course/129/syllabus" target="_blank" rel="noopener noreferrer">
              «Анализ данных в R»
            </a>{' '}
            на Stepik за 3 года: таблица событий (просмотр, прохождение, начало попытки шага) и таблица
            сабмитов (правильные / неправильные ответы) с unix-таймстемпами. Никаких готовых признаков —
            только сырые события.
          </>
        ),
      },
      {
        title: 'Целевая переменная',
        text: 'Пользователь считается прошедшим курс, если он выполнил более 170 шагов.',
      },
      {
        title: 'Предобработка данных',
        text: 'Для каждого пользователя было найдено время первого события и отфильтрованы только действия в рамках первых 3 дней активности. Это имитирует реальный сценарий: предсказываем удержание на раннем этапе, не зная будущего.',
      },
      {
        title: 'Дисбаланс классов',
        text: 'В процессе анализа стало понятно, что задача имеет сильный дисбаланс классов: из ~17 985 пользователей курс прошли только ~1 425 (около 8%). Accuracy стала бессмысленной метрикой — модель, всегда предсказывающая "не пройдёт", даёт 92% точности. В качестве основной метрики был выбран ROC-AUC, так как он оценивает качество ранжирования пользователей по вероятности прохождения курса независимо от порога классификации.',
      },
      {
        title: 'Фиче инжиниринг',
        text: 'Из событий было извлечено 13 базовых признаков: количество дней активности, шагов с попытками, правильных и неправильных ответов, доля правильных с первой попытки, конверсия просмотр→прохождение, часы активности, последний результат и др. Затем методом перебора были протестированы 91 полиномиальный признак (квадраты и попарные произведения). Лучшие 6 добавлены в итоговый набор: view_to_pass × active_hours, days × first_try_ratio, wrong × viewed, days × wrong, wrong², steps_tried × viewed.',
      },
      {
        title: 'Выбор модели',
        text: 'Было обучено и сравнено 4 модели с учётом дисбаланса классов (class_weight / scale_pos_weight): Logistic Regression, Random Forest, Gradient Boosting и XGBoost. XGBoost показал лучший ROC-AUC. Для него был проведён RandomizedSearchCV по 100 конфигурациям гиперпараметров с оптимизацией по ROC-AUC.',
      },
      {
        title: 'Итоговая модель',
        text: 'Выбрана XGBoost с ROC-AUC = 0.8413. Из пользователей, реально прошедших курс, модель верно определяет 73.3%. Из тех, кто курс бросил — верно определяет ~79.7%.',
      },
      {
        title: 'Деплой',
        text: 'Модель упакована в Docker-контейнер с FastAPI-сервисом инференса. Рядом развёрнут Node.js бэкенд, который хранит предвычисленные признаки пользователей и проксирует запросы к модели. Фронтенд на React обращается к бэкенду.',
      },
    ],
  },

  en: {
    locale: 'en-US',
    title: 'Stepik Retention Model',
    subtitle: "Predicting online course completion from a user's first three days of activity",
    infoBtn: 'How was the model built?',
    modalTitle: 'How the model was built',
    close: 'Close',
    loadingUsers: 'Loading users...',
    actionMain: 'Click the button to select a random user and predict whether they will complete the course',
    usersFrom: 'users from the',
    courseName: 'Data Analysis in R',
    onStepik: 'course on Stepik',
    loading: '⏳ Loading...',
    randomUser: '🎲 Random user',
    user: 'User',
    modelPrediction: 'Model prediction',
    willComplete: 'Will complete the course',
    willNotComplete: 'Will not complete the course',
    probability: 'Completion probability',
    userData: 'User activity during the first three days',
    loadUsersError: 'Failed to load users',
    requestError: 'Request failed',
    features: {
      days: 'Active days',
      steps_tried: 'Steps attempted',
      correct: 'Correct answers',
      wrong: 'Incorrect answers',
      correct_ratio: 'Correct answer rate',
      viewed: 'Steps viewed',
      passed: 'Steps completed',
      view_to_pass_ratio: 'View-to-completion rate',
      first_try_ratio: 'First-attempt success rate',
      active_hours: 'Hours of activity',
      last_sub_correct: 'Last answer was correct',
      attempts_per_step: 'Attempts per step',
      first_day_ratio: 'Share of activity on day 1',
      'view_to_pass_ratio active_hours': 'View-to-completion rate × hours of activity',
      'days first_try_ratio': 'Active days × first-attempt success rate',
      'wrong viewed': 'Incorrect answers × steps viewed',
      'days wrong': 'Active days × incorrect answers',
      'wrong^2': 'Incorrect answers squared',
      'steps_tried viewed': 'Steps attempted × steps viewed',
    },
    description: [
      {
        title: 'Source data',
        text: (
          <>
            We started with three years of raw activity logs from Stepik's{' '}
            <a href="https://stepik.org/course/129/syllabus" target="_blank" rel="noopener noreferrer">
              Data Analysis in R
            </a>{' '}
            course: an event table (views, completions, and the start of step attempts) and a submission
            table (correct and incorrect answers), both with Unix timestamps. There were no prepared
            features, only raw events.
          </>
        ),
      },
      {
        title: 'Target variable',
        text: 'A user is considered to have completed the course if they finish more than 170 steps.',
      },
      {
        title: 'Data preprocessing',
        text: 'For each user, we found the time of their first event and kept only activity from the first three days. This mirrors a real-world scenario: predicting course completion early, without knowing what happens later.',
      },
      {
        title: 'Class imbalance',
        text: 'The data is highly imbalanced: only about 1,425 of roughly 17,985 users completed the course (around 8%). Accuracy would be misleading: a model that always predicts non-completion would be 92% accurate. We chose ROC-AUC as the main metric because it measures how well the model ranks users by their likelihood of completion, regardless of the classification threshold.',
      },
      {
        title: 'Feature engineering',
        text: 'We extracted 13 base features from the events, including active days, steps attempted, correct and incorrect answers, first-attempt success rate, view-to-completion rate, hours of activity, and the latest answer. We then tested 91 polynomial features (squares and pairwise products). The six best were added to the final set: view_to_pass × active_hours, days × first_try_ratio, wrong × viewed, days × wrong, wrong², and steps_tried × viewed.',
      },
      {
        title: 'Model selection',
        text: 'We trained and compared four models with adjustments for class imbalance (class_weight / scale_pos_weight): Logistic Regression, Random Forest, Gradient Boosting, and XGBoost. XGBoost achieved the best ROC-AUC. We then used RandomizedSearchCV to evaluate 100 hyperparameter configurations, optimizing for ROC-AUC.',
      },
      {
        title: 'Final model',
        text: 'The selected XGBoost model achieved a ROC-AUC of 0.8413. It correctly identifies 73.3% of users who completed the course and about 79.7% of those who did not.',
      },
      {
        title: 'Deployment',
        text: 'The model runs in a Docker container with a FastAPI inference service. A Node.js backend stores precomputed user features and forwards requests to the model. The React frontend calls the backend.',
      },
    ],
  },
};

const LangContext = createContext(null);

export function LangProvider({ children }) {
  const [lang, setLangState] = useState(detectLang);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  const setLang = (next) => {
    if (!LANGS.includes(next)) return;
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch (e) {
      /* приватный режим — выбор просто не переживёт перезагрузку */
    }
    // Держим адрес в соответствии с выбором, чтобы ссылку можно было скопировать.
    const url = new URL(window.location.href);
    url.searchParams.set('lang', next);
    window.history.replaceState({}, '', url);
  };

  const t = (key) => {
    const value = DICT[lang][key];
    return value === undefined ? DICT[DEFAULT_LANG][key] : value;
  };

  return <LangContext.Provider value={{ lang, setLang, t }}>{children}</LangContext.Provider>;
}

export function useLang() {
  const ctx = useContext(LangContext);
  if (!ctx) throw new Error('useLang вызван вне LangProvider');
  return ctx;
}
