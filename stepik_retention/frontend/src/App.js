import React, { useState, useEffect } from 'react';
import './App.css';
import { LangProvider, useLang } from './i18n';
import LangSwitch from './components/LangSwitch';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL || '';

const INTEGER_FEATURES = new Set([
  'days', 'steps_tried', 'correct', 'wrong', 'viewed', 'passed',
  'last_sub_correct', 'wrong^2', 'wrong viewed', 'days wrong', 'steps_tried viewed'
]);

function AppInner() {
  const { t } = useLang();
  const [userIds, setUserIds] = useState([]);
  const [loading, setLoading] = useState(false);
  const [loadingUsers, setLoadingUsers] = useState(true);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [showModal, setShowModal] = useState(false);

  useEffect(() => {
    const fetchUsers = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/users`);
        if (!res.ok) throw new Error(t('loadUsersError'));
        const data = await res.json();
        setUserIds(data.userIds || []);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoadingUsers(false);
      }
    };
    // Список пользователей от языка не зависит — грузим один раз.
    fetchUsers();
  }, []);

  const pickRandomUser = async () => {
    if (userIds.length === 0) return;
    setError(null);
    setResult(null);
    const randomId = userIds[Math.floor(Math.random() * userIds.length)];
    setLoading(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/predict/${randomId}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || data.error || t('requestError'));
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const featureLabels = t('features');

  return (
    <div className="App">
      <LangSwitch style={{ position: 'fixed', top: '1.25rem', left: '1.25rem', zIndex: 50 }} />
      <button className="info-btn" onClick={() => setShowModal(true)}>
        {t('infoBtn')}
      </button>

      <header className="header">
        <h1>{t('title')}</h1>
        <p className="subtitle">{t('subtitle')}</p>
      </header>

      {showModal && (
        <div className="modal-overlay" onClick={() => setShowModal(false)}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <h2>{t('modalTitle')}</h2>
              <button className="modal-close" aria-label={t('close')} onClick={() => setShowModal(false)}>✕</button>
            </div>
            <div className="modal-body">
              {t('description').map((section, i) => (
                <div key={i} className="modal-section">
                  <div className="modal-section-number">{i + 1}</div>
                  <div className="modal-section-content">
                    <h3>{section.title}</h3>
                    <p>{section.text}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      <main className="main">
        {loadingUsers ? (
          <div className="loading-state">{t('loadingUsers')}</div>
        ) : (
          <>
            <div className="action-block">
              <div className="action-description">
                <p className="action-description-main">{t('actionMain')}</p>
                <p className="action-description-sub">
                  {userIds.length.toLocaleString(t('locale'))} {t('usersFrom')}{' '}
                  <a
                    href="https://stepik.org/course/129/syllabus"
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {t('courseName')}
                  </a>{' '}
                  {t('onStepik')}
                </p>
              </div>

              <button
                className="random-btn"
                onClick={pickRandomUser}
                disabled={loading || userIds.length === 0}
              >
                {loading ? t('loading') : t('randomUser')}
              </button>
            </div>

            {error && (
              <div className="error-box">
                {error}
              </div>
            )}

            {result && (
              <div className="result-card">
                <div className="user-id-header">
                  <h2>{t('user')} #{result.userId}</h2>
                </div>

                <div className="model-output">
                  <div className="model-output-label">{t('modelPrediction')}</div>
                  <div className="model-output-content">
                    <div className={`prediction-badge ${result.willComplete ? 'complete' : 'incomplete'}`}>
                      {result.willComplete ? t('willComplete') : t('willNotComplete')}
                    </div>
                    <div className="probability">
                      {t('probability')}: {(result.probability * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                <div className="user-data-section">
                  <h3>{t('userData')}</h3>
                  <div className="features-grid">
                    {Object.entries(result.userData || {}).map(([key, value]) => (
                      <div key={key} className="feature-item">
                        <span className="feature-label">{featureLabels[key] || key}</span>
                        <span className="feature-value">
                          {typeof value === 'number'
                            ? INTEGER_FEATURES.has(key)
                              ? value.toFixed(0)
                              : value < 1 && value > 0
                              ? value.toFixed(3)
                              : value.toFixed(1)
                            : value}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <LangProvider>
      <AppInner />
    </LangProvider>
  );
}
